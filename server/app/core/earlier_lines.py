"""The last lines of the page before, so that people keep talking the same way.

English does not show how polite someone is, so every page would decide it
anew. Kept in memory only, and never part of what makes a stored translation
valid: a page that is read again needs no new translation.
"""
from __future__ import annotations

import re
from collections import OrderedDict

from app.models.schemas import TranslationResult

LINES, CHARACTERS, WORKS = 8, 800, 20


class EarlierLines:
    def __init__(self) -> None:
        self._works: OrderedDict[str, tuple[str, list[tuple[str, str]]]] = OrderedDict()

    def before(self, work: str, page: str) -> list[tuple[str, str]]:
        last, lines = self._works.get(work, ("", []))
        return [] if last == page else lines

    def remember(self, work: str, page: str, results: list[TranslationResult]) -> None:
        lines: list[tuple[str, str]] = []
        room = CHARACTERS
        for result in reversed(results):
            source, text = (re.sub(r"\s+", " ", value).strip() for value in (result.source_text, result.translated_text))
            # Signs and single cries tell nothing about how someone talks.
            if not result.success or len(source.split()) < 3 or not text:
                continue
            room -= len(source) + len(text)
            if room < 0 or len(lines) == LINES:
                break
            lines.insert(0, (source, text))
        if not work or not lines:
            return
        self._works[work] = (page, lines)
        self._works.move_to_end(work)
        while len(self._works) > WORKS:
            self._works.popitem(last=False)
