"""The translation engine: the local server with OCR and translation, in its own process.

The window starts it, tells it to stop through a named event and starts it
again when it ends with EXIT_RESTART. Only the end of the process returns the
2 GB that the GPU libraries hold.
"""
from __future__ import annotations

import logging
import os
import socket
import sys
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app_paths import engine_environment, local_dir, logs_dir, models_dir, share_code
from win32_process import Event, Job, show_window_of, wait_any

EXIT_RESTART = 75
EXIT_PORT_IN_USE = 76
logger = logging.getLogger("engine")


def holds_model_libraries() -> bool:
    return any(name in sys.modules for name in ("paddle", "onnxruntime"))


def listen(port: int, seconds: float = 3) -> socket.socket:
    """Take the port, waiting a moment for an engine that is just ending."""
    deadline = time.monotonic() + seconds
    while True:
        listener = socket.socket()
        try:
            listener.bind(("127.0.0.1", port))
            return listener
        except OSError:
            listener.close()
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.1)


class Engine:
    def __init__(self, root: Path):
        root = root.absolute()
        os.environ.update(engine_environment(root))
        # Paddle cannot open a file whose path has letters such as Korean ones, which the name of
        # a Windows account may have. It gets a path from here instead, so this folder must stay.
        os.chdir(root)
        os.environ["PADDLE_PDX_CACHE_HOME"] = models_dir(Path()).as_posix()
        # Imported here: the window uses this file's exit codes without the server.
        import uvicorn
        from app.main import create_app
        from local_services import LocalServiceManager

        self.exit_code = 0
        self.services = LocalServiceManager(root)
        self.application = create_app()
        self.application.state.local_service_manager = self.services
        # It can be installed while the engine runs, and an older installation does without it.
        local_ai = self.application.state.services.translators.providers["ollama"]
        local_ai.has_model, local_ai.own_models = self.services.has_model, self.services.own_model_sizes
        self.application.state.restart_app = self.request_restart
        self.application.state.holds_models = lambda: (
            holds_model_libraries() or self.services.ollama_started or self.services.libretranslate_started)
        if window := os.environ.get("WIT_WINDOW_PROCESS"):
            self.application.state.show_window = lambda: show_window_of(int(window))
        self.application.state.share_code = lambda code: share_code(root, code)
        try:
            share_code(root, self.application.state.services.settings.get_or_create_pairing_token())
        except OSError:
            # An extension that is connected already works without it.
            logger.exception("Could not give the extension its code")
        self.server = uvicorn.Server(uvicorn.Config(
            self.application, log_level="warning", access_log=False, log_config=None, timeout_graceful_shutdown=5))
        self.application.state.is_stopping = lambda: self.server.should_exit

    def request_restart(self, while_on: bool = False) -> None:
        """Called once the models are freed and the answer was sent.

        ``while_on`` is for models freed while translation stays on. A page that began meanwhile goes first.
        """
        services = self.application.state.services
        wanted = not services.jobs.active_count if while_on else not services.preferences.translation_enabled
        if holds_model_libraries() and wanted:
            self.exit_code = EXIT_RESTART
            self.server.should_exit = True

    def run(self, port: int, on_ready=lambda: None) -> int:
        try:
            listener = listen(port)
        except OSError:
            return EXIT_PORT_IN_USE

        def announce() -> None:
            while not self.server.started:
                time.sleep(0.02)
            on_ready()

        threading.Thread(target=announce, name="announce-ready", daemon=True).start()
        try:
            self.server.run(sockets=[listener])
        finally:
            self.services.stop()
        return self.exit_code if self.server.started else 1


def keep_log(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(folder / "engine.log", maxBytes=1_000_000, backupCount=1, encoding="utf-8")
    handler.setLevel(logging.WARNING)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logging.getLogger().addHandler(handler)


def run_engine(channel: str, port: int) -> int:
    """Entry point of the engine process. ``channel`` names the window's job and events."""
    root = local_dir()
    keep_log(logs_dir(root))
    try:
        Job.join(channel)
        stop, ready = Event.open(channel + "-stop"), Event.open(channel + "-ready")
        engine = Engine(root)

        def watch() -> None:
            wait_any([stop.handle])
            engine.server.should_exit = True

        threading.Thread(target=watch, name="wait-for-stop", daemon=True).start()
        return engine.run(port, ready.set)
    except Exception:
        logger.exception("The engine ended with an error")
        return 1
