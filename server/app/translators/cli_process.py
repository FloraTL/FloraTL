"""Run a vendor's command line program once and read its answer line by line.

Threads instead of asyncio's subprocess support, which on Windows needs a
particular event loop that the desktop app and the tests do not guarantee.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path


CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


def find_program(configured: str, name: str, candidates: Iterable[Path]) -> str | None:
    """Locate a real executable: ``.cmd`` wrappers would reinterpret the arguments."""
    if configured:
        return configured if Path(configured).is_file() else None
    for path in candidates:
        if path.is_file():
            return str(path)
    return shutil.which(f"{name}.exe" if sys.platform == "win32" else name)


def environment_without(prefixes: tuple[str, ...], keep: tuple[str, ...] = ()) -> dict[str, str]:
    return {key: value for key, value in os.environ.items()
            if key.upper() in keep or not key.upper().startswith(prefixes)}


class CLIProcess:
    def __init__(self, command: Sequence[str], folder: Path, environment: dict[str, str]) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self._process = subprocess.Popen(
            list(command), cwd=folder, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, encoding="utf-8", errors="replace", creationflags=CREATE_NO_WINDOW)
        self._errors: list[str] = []
        # An unread pipe fills up and blocks the program.
        self._error_reader = threading.Thread(target=lambda: self._errors.extend(self._process.stderr), daemon=True)
        self._error_reader.start()

    @property
    def alive(self) -> bool:
        return self._process.poll() is None

    @property
    def errors(self) -> str:
        return "".join(self._errors)

    def kill(self) -> None:
        if not self.alive:
            return
        if sys.platform == "win32":
            # Also ends helpers the program started.
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(self._process.pid)], capture_output=True, creationflags=CREATE_NO_WINDOW)
        if self.alive:
            self._process.kill()
        try:
            self._process.wait(5)  # Until then its files cannot be deleted.
        except subprocess.TimeoutExpired:
            pass

    def _send(self, text: str) -> None:
        try:
            self._process.stdin.write(text)
            self._process.stdin.close()
        except OSError:
            pass  # The program has ended; its exit code and error text say why.

    async def ask(self, text: str, on_line: Callable[[str], None], timeout: float) -> int:
        """Send ``text``, report every output line and return the exit code.

        The program never outlives this call, also when the page is cancelled.
        """
        loop = asyncio.get_running_loop()
        lines: asyncio.Queue[str | None] = asyncio.Queue()

        def pump() -> None:
            try:
                for line in self._process.stdout:
                    loop.call_soon_threadsafe(lines.put_nowait, line)
                loop.call_soon_threadsafe(lines.put_nowait, None)
            except (RuntimeError, ValueError):
                pass  # The event loop or the pipe was closed meanwhile.

        threading.Thread(target=pump, daemon=True).start()
        try:
            async with asyncio.timeout(timeout):
                await asyncio.to_thread(self._send, text)
                while (line := await lines.get()) is not None:
                    on_line(line)
                code = await asyncio.to_thread(self._process.wait)
                await asyncio.to_thread(self._error_reader.join, 1)
                return code
        finally:
            if self.alive:
                await asyncio.shield(asyncio.to_thread(self.kill))
