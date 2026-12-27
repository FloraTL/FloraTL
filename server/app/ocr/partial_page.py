"""Show each balloon as soon as both its translation and its restoration exist.

Text arrives from the translation model on the event loop, restored artwork
from a worker thread, in any order. The complete page still follows at the end
and is authoritative; a partial result only appears earlier.
"""
from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable

from app.models.schemas import ImageRegion
from app.ocr.text_replacement import _normalized


class PageAbandoned(RuntimeError):
    """Nobody waits for this page any more; stop restoring it."""


class PartialPage:
    def __init__(self, emit: Callable[[ImageRegion], None] | None) -> None:
        self._emit = emit
        self._loop = asyncio.get_running_loop()
        self._closed = threading.Event()
        self._texts: dict[str, str] = {}
        self._images: dict[str, ImageRegion] = {}

    def close(self) -> None:
        self._closed.set()

    def translated(self, region_id: str, text: str) -> None:
        """Called on the event loop."""
        self._texts[region_id] = text
        self._show(region_id)

    def restored(self, region: ImageRegion) -> None:
        """Called on the restoration thread."""
        if self._closed.is_set():
            raise PageAbandoned
        try:
            self._loop.call_soon_threadsafe(self._keep, region)
        except RuntimeError as error:  # The event loop has ended.
            raise PageAbandoned from error

    def _keep(self, region: ImageRegion) -> None:
        self._images[region.id] = region
        self._show(region.id)

    def _show(self, region_id: str) -> None:
        text, region = self._texts.get(region_id, "").strip(), self._images.get(region_id)
        if (
            self._emit is None or self._closed.is_set() or not text or region is None
            or region.background_patch is None or _normalized(text) == _normalized(region.source_text)
        ):
            return
        self._emit(region.model_copy(update={
            "translated_text": text, "translation_success": True, "translation_error": None,
        }))
