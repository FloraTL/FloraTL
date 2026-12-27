"""Free a local translation program as soon as it is neither chosen nor needed."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from app.core.warm_models import IdleReleaser

logger = logging.getLogger(__name__)
LOCAL_TRANSLATORS = ("ollama", "libretranslate")


class LocalTranslators:
    """Knows which pages use which local program.

    The idle time in ``IdleReleaser`` starts again with every page, also with one
    that an external service translated, so by itself it kept an unused model on the GPU for
    as long as the user went on reading.
    """

    def __init__(self, delay: float, free: Callable[[str], Awaitable[None]], chosen: Callable[[], str]):
        self._free = free
        self._chosen = chosen
        self._pages: dict[asyncio.Task, tuple[str, set[str]]] = {}
        self._tidying: asyncio.Task | None = None
        self._again = False
        # A program that stands in for a failing service stays for the next pages:
        # loading it for each of them would take longer than translating.
        self.stand_in = IdleReleaser(delay, self._tidy, lambda: any(self._in_use(name) for name in LOCAL_TRANSLATORS))

    def begin(self, provider: str) -> None:
        # What a page asks for although another translator is chosen is borrowed too.
        borrowed = {provider} if provider in LOCAL_TRANSLATORS and provider != self._chosen() else set()
        self._pages[asyncio.current_task()] = (provider, borrowed)
        self.tidy()

    @property
    def busy(self) -> bool:
        return bool(self._pages)

    def borrow(self, name: str) -> None:
        """The current page needs this program in place of the one it asked for."""
        page = self._pages.get(asyncio.current_task())
        if page is not None:
            page[1].add(name)

    def end(self) -> None:
        _, borrowed = self._pages.pop(asyncio.current_task(), ("", set()))
        if borrowed:
            self.stand_in.touch()

    def choice_changed(self) -> None:
        self.stand_in.cancel()
        self.tidy()

    def tidy(self) -> None:
        """Free what is not needed, without keeping the caller waiting."""
        if self.stand_in.pending:
            return
        if self._tidying is not None and not self._tidying.done():
            self._again = True
            return
        self._tidying = asyncio.create_task(self._tidy_until_settled())

    def cancel(self) -> None:
        self.stand_in.cancel()
        if self._tidying is not None:
            self._tidying.cancel()

    def _in_use(self, name: str) -> bool:
        return any(name == provider or name in borrowed for provider, borrowed in self._pages.values())

    async def _tidy_until_settled(self) -> None:
        while True:
            self._again = False
            await self._tidy()
            if not self._again:
                return

    async def _tidy(self) -> None:
        for name in LOCAL_TRANSLATORS:
            while name != self._chosen() and self._in_use(name):
                await asyncio.sleep(0.1)  # A page that is being translated keeps its translator.
            if name == self._chosen() or (self.stand_in.pending and asyncio.current_task() is self._tidying):
                continue
            try:
                await self._free(name)
            except Exception:
                logger.exception("Could not free %s", name)
