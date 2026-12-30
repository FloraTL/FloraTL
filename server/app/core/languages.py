"""The languages of comics and translations. Another one is a line here, once its quality was measured.

Without a text of its own in ``locales`` its name for the user comes from the browser (``Intl.DisplayNames``).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    code: str
    # For prompts: models follow English instructions most reliably.
    english: str
    script: str
    # The model of PaddleOCR that reads it. English comics are read better with the Japanese one than with its own.
    reader: str
    # Whether the user can choose it for the comic, and for the translation.
    source: bool = False
    target: bool = False
    # How a name such as 灯里 or Emma is spelled in it.
    example: str = ""
    # The usual font of translations: that of Windows, then one that surely has these letters.
    font: str = "system-ui, 'Noto Sans KR', sans-serif"
    # As HTML writes it, which decides between the Chinese and the Japanese form of a character.
    html: str = ""


# Korean can only be translated into: the reader does not know its letters.
LANGUAGES = {language.code: language for language in (
    Language("en", "English", "latin", "japanese", source=True, target=True, example="Akari"),
    Language("ko", "Korean", "korean", "korean", target=True, example="아카리"),
    Language("ja", "Japanese", "japanese", "japanese", source=True, target=True, example="エマ",
             font="system-ui, 'Yu Gothic UI', 'Noto Sans JP', sans-serif"),
    Language("zh", "Simplified Chinese", "chinese", "chinese", source=True, target=True, example="灯里",
             font="system-ui, 'Microsoft YaHei UI', 'Noto Sans SC', sans-serif", html="zh-CN"),
    Language("zh-TW", "Traditional Chinese", "chinese-traditional", "chinese-traditional", source=True, target=True, example="燈里",
             font="system-ui, 'Microsoft JhengHei UI', 'Noto Sans TC', sans-serif"),
    # Known to the models, but never tried with comics.
    Language("es", "Spanish", "latin", "latin"),
    Language("fr", "French", "latin", "latin"),
    Language("de", "German", "latin", "latin"),
    Language("pt", "Portuguese", "latin", "latin"),
    Language("it", "Italian", "latin", "latin"),
    Language("ru", "Russian", "cyrillic", "cyrillic"),
    Language("ar", "Arabic", "arabic", "arabic"),
    Language("th", "Thai", "thai", "thai"),
    Language("vi", "Vietnamese", "latin", "latin"),
    Language("hi", "Hindi", "devanagari", "devanagari"),
)}
SOURCES = tuple(code for code, language in LANGUAGES.items() if language.source)
TARGETS = tuple(code for code, language in LANGUAGES.items() if language.target)


def english(code: str) -> str:
    return LANGUAGES[code].english if code in LANGUAGES else code


def offered() -> dict[str, object]:
    """What the window lets the user choose from."""
    return {"sources": SOURCES, "targets": {
        code: {"example": LANGUAGES[code].example, "font": LANGUAGES[code].font} for code in TARGETS}}
