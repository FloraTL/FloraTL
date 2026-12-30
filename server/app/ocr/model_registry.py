from __future__ import annotations

from dataclasses import dataclass

from app.core.languages import LANGUAGES


@dataclass(frozen=True, slots=True)
class ModelDefinition:
    id: str
    display_name: str
    group: str
    paddle_lang: str
    version: str = "PP-OCRv5"


MODELS: dict[str, ModelDefinition] = {
    "korean": ModelDefinition("korean", "Korean", "korean", "korean"),
    "english": ModelDefinition("english", "English", "latin", "en"),
    "japanese": ModelDefinition("japanese", "Japanese", "japanese", "japan", "PP-OCRv6"),
    "chinese": ModelDefinition("chinese", "Simplified Chinese", "chinese", "ch"),
    "chinese-traditional": ModelDefinition("chinese-traditional", "Traditional Chinese", "chinese-traditional", "chinese_cht"),
    "latin": ModelDefinition("latin", "Latin letters", "latin", "latin"),
    "cyrillic": ModelDefinition("cyrillic", "Cyrillic", "cyrillic", "cyrillic"),
    "arabic": ModelDefinition("arabic", "Arabic", "arabic", "arabic"),
    "thai": ModelDefinition("thai", "Thai", "thai", "th"),
    "devanagari": ModelDefinition("devanagari", "Devanagari", "devanagari", "devanagari"),
}


def model_for_language(language: str) -> str:
    """Also for a page of an unknown language: the Japanese model knows Latin letters too, and vertical lines far better."""
    if language == "auto":
        return "japanese"
    return LANGUAGES[language].reader if language in LANGUAGES else "english"
