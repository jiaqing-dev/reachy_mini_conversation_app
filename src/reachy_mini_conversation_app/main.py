"""Entrypoint for the Reachy Mini conversation app."""

from __future__ import annotations
import sys
import time
import asyncio
import logging
import argparse
import threading
from typing import TYPE_CHECKING, Any, Optional
from pathlib import Path
from collections.abc import Callable, Awaitable

from fastapi import FastAPI, Request, Response

from reachy_mini import ReachyMini, ReachyMiniApp
from reachy_mini_conversation_app import app_lifecycle
from reachy_mini_conversation_app.utils import (
    parse_args,
    setup_logger,
    log_connection_troubleshooting,
)
from reachy_mini_conversation_app.config import resolve_instance_path


if TYPE_CHECKING:
    from reachy_mini_conversation_app.console import LocalStream


_import_warmup_thread: threading.Thread | None = None


def start_import_warmup() -> threading.Thread:
    """Preload heavy modules in the background while the robot connects.

    The openai realtime tree (~1.5s on the robot) is needed by the realtime
    handler, but not before the robot / media pipelines are up. Importing it
    on a side thread overlaps that cost with robot initialization instead of
    paying it serially. Idempotent; errors are deferred to the real import
    site, which reports them with full context.
    """
    global _import_warmup_thread
    if _import_warmup_thread is None:

        def _preload() -> None:
            try:
                # AsyncOpenAI.realtime is a cached_property whose module tree
                # (~1.6s on the CM4) otherwise loads lazily INSIDE the ws
                # connect phase; same for the websockets client the SDK pulls
                # in __aenter__. Importing plain openai does NOT cover these.
                import openai.resources.realtime  # noqa: F401
                import websockets.asyncio.client  # noqa: F401

                import reachy_mini_conversation_app.huggingface_realtime  # noqa: F401
            except Exception:
                logging.getLogger(__name__).debug("Import warmup failed", exc_info=True)

        _import_warmup_thread = threading.Thread(target=_preload, name="import-warmup", daemon=True)
        _import_warmup_thread.start()
    return _import_warmup_thread


def _ensure_calm_motion(robot: ReachyMini, logger: logging.Logger) -> None:
    """Keep SDK audio-reactive head wobbling off.

    ``enable_wobbling()`` drives large head offsets from TTS and ``play_sound``
    (including lullabies). Presence instead comes from MovementManager idle
    breathing: gentle antenna sway plus a soft body z-sway. Call this at
    dialogue start, wake listen, sleep, and shutdown.
    """
    try:
        robot.disable_wobbling()
        logger.info("Audio-reactive head wobbling disabled (calm antenna/body sway only).")
    except Exception as e:
        logger.warning("Failed to disable head wobbling: %s", e)


def _start_inactivity_timeout_thread(
    timeout_minutes: float,
    stream_manager: LocalStream,
    logger: logging.Logger,
    app_stop_event: threading.Event | None,
    go_to_sleep: Callable[[], dict[str, Any]] | None = None,
    cancel_event: threading.Event | None = None,
) -> threading.Thread:
    """Start a daemon that puts the app to sleep after inactivity."""
    timeout_seconds = timeout_minutes * 60.0

    def poll_inactivity_timeout() -> None:
        logger.info("App inactivity timeout enabled: %.1f minutes.", timeout_minutes)
        while app_stop_event is None or not app_stop_event.is_set():
            if cancel_event is not None and cancel_event.is_set():
                return
            elapsed = stream_manager.seconds_since_activity()
            if elapsed >= timeout_seconds:
                logger.info("No activity for %.1f minutes; going to sleep.", elapsed / 60.0)
                try:
                    if go_to_sleep is not None:
                        go_to_sleep()
                    else:
                        stream_manager.close()
                except Exception as e:
                    logger.error("Error while going to sleep after inactivity timeout: %s", e)
                    try:
                        stream_manager.close()
                    except Exception as close_error:
                        logger.error("Error while closing stream manager after inactivity timeout: %s", close_error)
                return
            time.sleep(1.0)

    thread = threading.Thread(target=poll_inactivity_timeout, daemon=True)
    thread.start()
    return thread


def main() -> None:
    """Entrypoint for the Reachy Mini conversation app."""
    args, _ = parse_args()
    if args.command == "tool-spaces":
        from reachy_mini_conversation_app.tool_spaces import handle_tool_spaces_command

        logger = setup_logger(args.debug)
        try:
            raise SystemExit(handle_tool_spaces_command(args))
        except Exception as exc:
            logger.error("tool-spaces command failed: %s", exc)
            raise SystemExit(1) from exc
    run(args)


def run(
    args: argparse.Namespace,
    robot: ReachyMini = None,
    app_stop_event: Optional[threading.Event] = None,
    settings_app: Optional[FastAPI] = None,
    instance_path: Optional[str] = None,
) -> None:
    """Run the Reachy Mini conversation app."""
    start_import_warmup()
    # Putting these dependencies here makes the dashboard faster to load when the conversation app is installed
    from reachy_mini_conversation_app.moves import MovementManager
    from reachy_mini_conversation_app.config import (
        HF_LOCAL_CONNECTION_MODE,
        config,
        set_instance_path,
        resolve_wake_words,
        set_custom_profile,
        get_hf_connection_selection,
        resolve_app_timeout_minutes,
        resolve_wake_word_threshold,
        resolve_wake_word_cooldown_s,
        resolve_wake_word_model_uris,
        refresh_runtime_config_from_env,
    )
    from reachy_mini_conversation_app.settings_store import load_settings_into_runtime
    from reachy_mini_conversation_app.startup_settings import load_startup_settings_into_runtime

    logger = setup_logger(args.debug)
    logger.info("Starting Reachy Mini Conversation App")
    set_instance_path(instance_path)

    if instance_path is not None:
        try:
            from dotenv import load_dotenv

            env_path = Path(instance_path) / ".env"
            if env_path.exists():
                load_dotenv(dotenv_path=str(env_path), override=True)
                refresh_runtime_config_from_env()
                logger.info("Loaded instance configuration from %s", env_path)
        except Exception as e:
            logger.warning("Failed to load instance configuration: %s", e)

        try:
            load_startup_settings_into_runtime(instance_path)
        except Exception as e:
            logger.warning("Failed to load startup settings: %s", e)

    # After the .env: what the user changed through the UI wins over it.
    load_settings_into_runtime(instance_path)

    logger.info(
        "Configured Hugging Face realtime backend, connection mode: %s",
        get_hf_connection_selection().mode,
    )

    from reachy_mini_conversation_app.console import LocalStream
    from reachy_mini_conversation_app.rfid_routes import accessory_personality_on_reader
    from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
    from reachy_mini_conversation_app.conversation_handler import ConversationHandler

    if robot is None:
        try:
            robot_kwargs = {}
            if args.robot_name is not None:
                robot_kwargs["robot_name"] = args.robot_name

            logger.info("Initializing ReachyMini (SDK will auto-detect appropriate backend)")
            robot = ReachyMini(**robot_kwargs)

        except TimeoutError as e:
            logger.error(f"Connection timeout: Failed to connect to Reachy Mini daemon. Details: {e}")
            log_connection_troubleshooting(logger, args.robot_name)
            sys.exit(1)

        except ConnectionError as e:
            logger.error(f"Connection failed: Unable to establish connection to Reachy Mini. Details: {e}")
            log_connection_troubleshooting(logger, args.robot_name)
            sys.exit(1)

        except Exception as e:
            logger.error(f"Unexpected error during robot initialization: {type(e).__name__}: {e}")
            logger.error("Please check your configuration and try again.")
            sys.exit(1)

    wake_words = resolve_wake_words(getattr(args, "wake_words", None))
    wake_word_enabled = bool(
        getattr(args, "wake_word", False) or getattr(args, "wake_words", None) or config.WAKE_WORD_ENABLED
    )
    if wake_word_enabled:
        from reachy_mini_conversation_app.audio.wake_word import wake_word_display_names

        logger.info(
            "Wake-word mode enabled: conversation starts after %s.",
            wake_word_display_names(wake_words),
        )
    else:
        app_lifecycle.wake_up_if_sleeping(robot, logger)

    movement_manager = MovementManager(current_robot=robot)

    deps = ToolDependencies(
        reachy_mini=robot,
        movement_manager=movement_manager,
        instance_path=instance_path,
        # --no-camera is a hard off; otherwise the persisted vision.* switch decides.
        camera_enabled=not args.no_camera and config.CAMERA_ENABLED,
    )

    def build_handler() -> ConversationHandler:
        """Build a Hugging Face realtime handler for the current runtime config."""
        from reachy_mini_conversation_app.huggingface_realtime import HuggingFaceRealtimeHandler

        hf_connection_selection = get_hf_connection_selection()
        transport_label = (
            "Hugging Face direct websocket"
            if hf_connection_selection.mode == HF_LOCAL_CONNECTION_MODE and hf_connection_selection.has_target
            else "Hugging Face session proxy"
        )
        logger.info("Using Hugging Face realtime handler (%s)", transport_label)
        return HuggingFaceRealtimeHandler(deps, instance_path=instance_path)

    # An accessory already on the head at launch names the personality to start as,
    # read before the first handler is built so it is not applied as a change later.
    accessory_personality = accessory_personality_on_reader()
    if accessory_personality is not None:
        set_custom_profile(accessory_personality)
        if config.REACHY_MINI_CUSTOM_PROFILE != accessory_personality:
            # A profile pinned for this instance outranks an accessory.
            logger.info("Accessory on the reader ignored: a profile is pinned for this instance")
            accessory_personality = None
        else:
            logger.info("Accessory on the reader selects personality %r", accessory_personality)

    handler = build_handler()

    stream_manager: LocalStream | None = None
    own_ui_server = None

    effective_settings_app = settings_app
    if args.ui and settings_app is None:
        effective_settings_app = FastAPI()

        @effective_settings_app.middleware("http")
        async def _no_cache(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
            """Serve everything no-store so browsers don't keep stale UI modules."""
            response = await call_next(request)
            response.headers["Cache-Control"] = "no-store"
            return response

    stream_manager = LocalStream(
        handler,
        robot,
        settings_app=effective_settings_app,
        instance_path=instance_path,
        handler_factory=build_handler,
        startup_accessory_personality=accessory_personality,
        tool_deps=deps,
        camera_forced_off=args.no_camera,
    )

    async def _announce(text: str) -> None:
        """Voice text through the live realtime handler (baby-care danger warnings)."""
        await stream_manager.handler.say(text)

    deps.announce = _announce

    # The page is served immediately, so the API must be live before the slow startup work below.
    if effective_settings_app is not None:
        stream_manager._init_settings_ui_if_needed()

    go_to_sleep_lock = threading.Lock()
    go_to_sleep_requested = threading.Event()
    # When wake-word mode is on, sleep closes the dialogue session and returns to listening.
    await_wake_after_sleep = threading.Event()

    def go_to_sleep_and_stop_app() -> dict[str, Any]:
        """Put Reachy to sleep, then stop the session (and app unless wake-word resume is on)."""
        if not go_to_sleep_lock.acquire(blocking=False):
            return {"status": "already_requested"}

        try:
            if go_to_sleep_requested.is_set():
                return {"status": "already_requested"}
            go_to_sleep_requested.set()

            # The model usually says goodbye in the same response that calls the tool.
            stream_manager.finish_speaking()

            logger.info("Going to sleep before stopping conversation app.")
            # First, while the app can still reach clients: the phone can't tell an exit from silence.
            stream_manager.emit_phase("ended", "sleep")
            sleep_error: str | None = None

            _ensure_calm_motion(robot, logger)
            try:
                from reachy_mini_conversation_app.audio.soft_music import stop_soft_music

                stop_soft_music(robot)
            except Exception as e:
                logger.debug("Error stopping soft music before sleep: %s", e)
            try:
                from reachy_mini_conversation_app import baby_care

                baby_care.stop_baby_care(movement_manager)
            except Exception as e:
                logger.debug("Error stopping baby care before sleep: %s", e)

            movement_manager.stop(reset_to_neutral=False)

            try:
                robot.goto_sleep()
            except Exception as e:
                sleep_error = f"{type(e).__name__}: {e}"
                logger.error("Failed to move Reachy Mini to sleep pose: %s", e)

            if wake_word_enabled:
                await_wake_after_sleep.set()
                local_stop_requested = True
                try:
                    stream_manager.close()
                except Exception as e:
                    local_stop_requested = False
                    logger.error("Error while closing stream manager after go_to_sleep: %s", e)
                result: dict[str, Any] = {
                    "status": "sleeping" if sleep_error is None else "stop_requested",
                    "awaiting_wake_word": True,
                    "stop_current_app_requested": False,
                    "local_stop_requested": local_stop_requested,
                }
                if sleep_error is not None:
                    result["error"] = f"go_to_sleep movement failed: {sleep_error}"
                return result

            stop_current_app_requested = False
            if app_stop_event is None or not app_stop_event.is_set():
                stop_current_app_requested = app_lifecycle.request_stop_current_app(robot, logger)
            local_stop_requested = True
            if app_stop_event is not None:
                app_stop_event.set()
            else:
                try:
                    stream_manager.close()
                except Exception as e:
                    local_stop_requested = False
                    logger.error("Error while closing stream manager after go_to_sleep: %s", e)

            result = {
                "status": "sleeping" if sleep_error is None else "stop_requested",
                "stop_current_app_requested": stop_current_app_requested,
                "local_stop_requested": local_stop_requested,
            }
            if sleep_error is not None:
                result["error"] = f"go_to_sleep movement failed: {sleep_error}"
            return result
        finally:
            go_to_sleep_lock.release()

    deps.go_to_sleep = go_to_sleep_and_stop_app

    def run_go_to_sleep_tool() -> dict[str, Any]:
        return app_lifecycle.run_go_to_sleep_tool(deps, logger)

    if args.ui and settings_app is None and effective_settings_app is not None:
        import uvicorn

        own_ui_server = uvicorn.Server(
            uvicorn.Config(effective_settings_app, host="0.0.0.0", port=7860, log_level="warning")
        )
        threading.Thread(target=own_ui_server.run, daemon=True, name="ui-server").start()
        logger.info("Web UI available at http://localhost:7860")

    try:
        app_lifecycle.initialize_tools_with_default_fallback(instance_path, logger)
    except Exception as e:
        logger.error("Failed to initialize tools: %s", e)
        sys.exit(1)

    # Each async service → its own thread/loop
    movement_manager.start()

    def poll_stop_event() -> None:
        """Poll the stop event to allow graceful shutdown.

        Deliberately does NOT put the robot to sleep: an external stop
        (mobile app, dashboard, app switch) means "stop this app", not
        "power the robot down" — the daemon returns it to the neutral
        pose afterwards, awake and ready for the next app. Sleeping is
        reserved for the explicit paths (the voice go_to_sleep tool and
        the inactivity timeout).
        """
        if app_stop_event is not None:
            app_stop_event.wait()

        logger.info("App stop event detected, shutting down...")
        try:
            stream_manager.close()
        except Exception as e:
            logger.error(f"Error while closing stream manager: {e}")

    if app_stop_event:
        threading.Thread(target=poll_stop_event, daemon=True).start()

    wake_detector = None
    if wake_word_enabled:
        from reachy_mini_conversation_app.audio.wake_word import WakeWordDetector, listen_for_wake_word

        try:
            wake_detector = WakeWordDetector(
                threshold=resolve_wake_word_threshold(),
                cooldown_s=resolve_wake_word_cooldown_s(),
                words=wake_words,
                model_uris=resolve_wake_word_model_uris(wake_words),
            )
        except Exception as e:
            logger.error("Failed to initialize wake-word detector: %s", e)
            sys.exit(1)

    try:
        while True:
            if wake_word_enabled:
                assert wake_detector is not None
                await_wake_after_sleep.clear()
                go_to_sleep_requested.clear()
                # Wake listen is mic-only; keep large head wobble off.
                _ensure_calm_motion(robot, logger)
                detected = listen_for_wake_word(
                    robot,
                    detector=wake_detector,
                    stop_event=app_stop_event,
                )
                if not detected:
                    break
                app_lifecycle.wake_up_if_sleeping(robot, logger)
                # Fresh realtime session for each wake → dialogue handoff.
                # Voice now lives on the personality (profile_voices); no startup_voice pin.
                stream_manager._install_handler(build_handler())

            # No enable_wobbling(): that path thrashs the head on TTS/music.
            # Idle BreathingMove already provides gentle antenna + soft body sway.
            _ensure_calm_motion(robot, logger)
            # start() is idempotent while the worker is alive; stop() clears it after sleep.
            movement_manager.start()

            inactivity_cancel = threading.Event()
            timeout_minutes = resolve_app_timeout_minutes()
            if timeout_minutes is not None:
                _start_inactivity_timeout_thread(
                    timeout_minutes,
                    stream_manager,
                    logger,
                    app_stop_event,
                    run_go_to_sleep_tool,
                    cancel_event=inactivity_cancel,
                )

            try:
                stream_manager.launch()
            finally:
                inactivity_cancel.set()

            if not wake_word_enabled:
                break
            if app_stop_event is not None and app_stop_event.is_set():
                break
            if not await_wake_after_sleep.is_set():
                # Stream closed without a wake-word sleep (external stop / keyboard).
                break
            logger.info("Conversation ended for sleep; returning to wake-word listening.")
    except KeyboardInterrupt:
        logger.info("Keyboard interruption in main thread... closing server.")
    finally:
        if own_ui_server is not None:
            own_ui_server.should_exit = True

        # Stop the motion writes without changing the robot's posture. If
        # the shutdown came from the voice go_to_sleep tool the robot is
        # already in the sleep pose; on a plain stop it stays awake and
        # the daemon returns it to neutral once the process exits.
        movement_manager.stop(reset_to_neutral=False)
        _ensure_calm_motion(robot, logger)

        # Ensure media is explicitly closed before disconnecting
        try:
            robot.media.close()
        except Exception as e:
            logger.debug(f"Error closing media during shutdown: {e}")

        # prevent connection to keep alive some threads
        robot.client.disconnect()
        time.sleep(1)
        logger.info("Shutdown complete.")


class ReachyMiniConversationApp(ReachyMiniApp):  # type: ignore[misc]
    """Reachy Mini Apps entry point for the conversation app."""

    custom_app_url = "http://0.0.0.0:7860/"
    dont_start_webserver = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Start preloading heavy imports before the robot/media init in wrapped_run."""
        start_import_warmup()
        super().__init__(*args, **kwargs)

    def run(self, reachy_mini: ReachyMini, stop_event: threading.Event) -> None:
        """Run the Reachy Mini conversation app."""
        asyncio.set_event_loop(asyncio.new_event_loop())

        args, _ = parse_args()

        instance_path = str(resolve_instance_path(self._get_instance_path().parent))
        run(
            args,
            robot=reachy_mini,
            app_stop_event=stop_event,
            settings_app=self.settings_app,
            instance_path=instance_path,
        )


if __name__ == "__main__":
    app = ReachyMiniConversationApp()
    try:
        app.wrapped_run()
    except KeyboardInterrupt:
        app.stop()
