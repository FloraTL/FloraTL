"""Tell a small model how the unusual words of a sentence are read, from the ruby of the page."""
from __future__ import annotations

import re
from collections.abc import Sequence

from app.models.schemas import TranslationItem


def _told(text: str, word: str, kana: str) -> str:
    # 僕（ぼく）っ子（こ） was still taken for a child, and 僕っ子（ぼくっこ） only by some models for what it is.
    # A name needs its kanji: in kana it runs into the words around it.
    return text.replace(word, kana if re.search("[っッ]", word) else f"{word}（{kana}）", 1)


def without_readings(item: TranslationItem, translation: str) -> str:
    """Once in a hundred texts the model repeats in brackets what it was told."""
    if not item.readings or re.search("[（(]", item.text):
        return translation
    return re.sub(r"\s*[（(][^()（）]*[)）]", "", translation).strip() or translation


def told_readings(items: Sequence[TranslationItem], source: str, target: str) -> list[TranslationItem]:
    """Measured for Korean. A name with a spelling of its own is not read again."""
    if target != "ko" or source not in ("ja", "auto"):
        return list(items)
    result = []
    for item in items:
        text = item.text
        for word, kana in sorted(item.readings.items(), key=lambda entry: -len(entry[0])):
            if word in text and not any(word in name or name in word for name in item.glossary):
                text = _told(text, word, kana)
        result.append(item if text == item.text else item.model_copy(update={"text": text}))
    return result
