from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelDefinition:
    id: str
    display_name: str
    languages: tuple[str, ...]
    group: str
    paddle_lang: str
    version: str = "PP-OCRv5"


MODELS: dict[str, ModelDefinition] = {
    "korean": ModelDefinition("korean", "한국어 OCR", ("ko",), "korean", "korean"),
    "english": ModelDefinition("english", "영어 OCR", ("en",), "latin", "en"),
    "japanese": ModelDefinition("japanese", "일본어 OCR", ("ja",), "japanese", "japan", "PP-OCRv6"),
    "chinese": ModelDefinition("chinese", "중국어 간체 OCR", ("zh",), "chinese", "ch"),
    "chinese-traditional": ModelDefinition("chinese-traditional", "중국어 번체 OCR", ("zh-TW",), "chinese-traditional", "chinese_cht"),
    "latin": ModelDefinition("latin", "라틴 문자 언어군 OCR", ("es", "fr", "de", "pt", "it", "vi"), "latin", "latin"),
    "cyrillic": ModelDefinition("cyrillic", "키릴 문자 언어군 OCR", ("ru",), "cyrillic", "cyrillic"),
    "arabic": ModelDefinition("arabic", "아랍어 OCR", ("ar",), "arabic", "arabic"),
    "thai": ModelDefinition("thai", "태국어 OCR", ("th",), "thai", "th"),
    "devanagari": ModelDefinition("devanagari", "데바나가리 문자 언어군 OCR", ("hi",), "devanagari", "devanagari"),
}


def model_for_language(language: str) -> str:
    # English comics are read better with the same model than with the English one.
    if language in {"auto", "en"}:
        # The Japanese PP-OCR model also recognizes common Latin characters and is
        # a substantially better default for vertical manga text than the English model.
        return "japanese"
    for model in MODELS.values():
        if language in model.languages:
            return model.id
    return "english"
