"""The window's button that translates what Chrome shows.

The program cannot call Chrome. The extension asks and is kept waiting until
the button is pressed, and then tells what became of it.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

# An extension that has slept asks again within a minute.
ANSWER_SECONDS = 70
# Chrome ends a background that waits longer than 30 seconds for an answer.
WAIT_SECONDS = 20
STEP_SECONDS = 0.2


class StartRequest:
    def __init__(self) -> None:
        self.number = 0
        # "asked", "started", "done" or "failed"; empty before the first time.
        self.phase = self.site = self.message = ""
        self._asked_at = 0.0
        self._taken = True

    def ask(self) -> int:
        self.number += 1
        self.phase, self.site, self.message = "asked", "", ""
        self._asked_at, self._taken = time.monotonic(), False
        return self.number

    def status(self) -> dict[str, object]:
        if self.phase == "asked" and time.monotonic() - self._asked_at > ANSWER_SECONDS:
            self.phase, self._taken = "failed", True
        return {"number": self.number, "phase": self.phase, "site": self.site, "message": self.message}

    async def wait(self, gone: Callable[[], Awaitable[bool]], stopping: Callable[[], bool], seconds: float = WAIT_SECONDS) -> int | None:
        """The number of a request that nobody has taken yet, or None after a while."""
        until = time.monotonic() + seconds
        while time.monotonic() < until and not stopping():
            self.status()
            # A browser that has left meanwhile must not take it. With two of them, one is enough.
            if not self._taken and not await gone() and not self._taken:
                self._taken = True
                return self.number
            await asyncio.sleep(STEP_SECONDS)
        return None

    def page_translated(self, site: str) -> None:
        """A tab goes on by itself, also when the button found no comic yet. What was said before is over then."""
        if self.phase in ("done", "failed"):
            self.phase, self.site, self.message = "done" if site else "", site, ""

    def report(self, number: int, phase: str, site: str = "", message: str = "") -> None:
        if number == self.number and phase in ("started", "done", "failed"):
            self.phase, self.site, self.message = phase, site or self.site, message
