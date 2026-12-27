"""Starts, watches, stops and restarts the engine for the window."""
from __future__ import annotations

import os
import subprocess
import threading
import time
from collections.abc import Callable

from engine_process import EXIT_PORT_IN_USE, EXIT_RESTART
from win32_process import Event, Job, wait_any

CREATE_NO_WINDOW = 0x08000000
# After this many unexpected ends within the window, the user decides.
CRASH_LIMIT, CRASH_WINDOW = 3, 120.0


class EngineSupervisor:
    """``state`` is starting, ready, stopped, failed or port_in_use."""

    def __init__(self, command: Callable[[str], list[str]], environment: Callable[[], dict[str, str]] = dict,
                 start_seconds: float = 120, stop_seconds: float = 15):
        self._command = command
        # Asked at every start, because the user can change how this PC reads.
        self._environment = environment
        self._start_seconds = start_seconds
        self._stop_seconds = stop_seconds
        self._wanted = False
        self._again = False
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop: Event | None = None
        self._runs = 0
        self.process: subprocess.Popen | None = None
        self.state = "stopped"

    def start(self) -> None:
        with self._lock:
            self._wanted = True
            if self._thread is None or not self._thread.is_alive():
                self.state = "starting"
                self._thread = threading.Thread(target=self._watch, name="engine-supervisor", daemon=True)
                self._thread.start()

    def restart(self) -> None:
        """Start again, also after the engine failed."""
        with self._lock:
            running = self._thread is not None and self._thread.is_alive()
            if running:
                self._again = True
                if self._stop is not None:
                    self._stop.set()
        if not running:
            self.start()

    def stop(self) -> None:
        with self._lock:
            self._wanted = False
            if self._stop is not None:
                self._stop.set()
            thread = self._thread
        if thread is not None:
            thread.join(self._stop_seconds + 10)

    def _watch(self) -> None:
        crashes: list[float] = []
        while True:
            with self._lock:
                if not self._wanted:
                    self.state = "stopped"
                    self._thread = None
                    return
                self._again = False
                self.state = "starting"
            try:
                code = self._run_once()
            except (OSError, subprocess.SubprocessError):
                code = None
            with self._lock:
                if not self._wanted or self._again or code == EXIT_RESTART:
                    continue
                crashes = [when for when in crashes if time.monotonic() - when < CRASH_WINDOW] + [time.monotonic()]
                if code == EXIT_PORT_IN_USE or len(crashes) >= CRASH_LIMIT:
                    self.state = "port_in_use" if code == EXIT_PORT_IN_USE else "failed"
                    self._thread = None
                    return

    def _run_once(self) -> int | None:
        """Run one engine until it ends or is asked to stop, and return its exit code."""
        self._runs += 1
        channel = f"WebImageTranslator-{os.getpid()}-{id(self)}-{self._runs}"
        job = Job.create(channel)
        stop, ready = Event.create(channel + "-stop"), Event.create(channel + "-ready")
        try:
            with self._lock:
                self._stop = stop
                if not self._wanted or self._again:
                    return None
                self.process = process = subprocess.Popen(
                    self._command(channel), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    # Without the last value, a PyInstaller program treats the engine as part of itself.
                    env={**os.environ, **self._environment(), "PYINSTALLER_RESET_ENVIRONMENT": "1"},
                    creationflags=CREATE_NO_WINDOW,
                )
            ended = int(process._handle)  # type: ignore[attr-defined]
            first = wait_any([ended, stop.handle, ready.handle], self._start_seconds)
            if first == 2:
                with self._lock:
                    self.state = "ready"
                wait_any([ended, stop.handle])
                stop.set()
                wait_any([ended], self._stop_seconds)
            # Before it is ready there is nothing to finish, and afterwards it had its time.
            job.terminate()
            if wait_any([ended], 5) is None:
                process.kill()
            return process.wait(5)
        finally:
            with self._lock:
                self._stop = None
            # Ends whatever the engine left behind.
            job.terminate()
            for item in (job, stop, ready):
                item.close()
