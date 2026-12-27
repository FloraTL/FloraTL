from __future__ import annotations

from typing import Protocol

from app.models.schemas import LanguageInfo, ProviderStatus, TranslationItem, TranslationResult


class TranslatorProvider(Protocol):
    provider_id: str
    display_name: str
    model_name: str

    async def health_check(self) -> ProviderStatus: ...
    async def get_supported_languages(self) -> list[LanguageInfo]: ...
    async def translate_batch(self, items: list[TranslationItem], source_language: str, target_language: str) -> list[TranslationResult]: ...


LANGUAGES = [
    LanguageInfo(code="ko", name="한국어", group="korean", core=True),
    LanguageInfo(code="en", name="영어", group="latin", core=True),
    LanguageInfo(code="ja", name="일본어", group="japanese", core=True),
    LanguageInfo(code="zh", name="중국어 간체", group="chinese", core=True),
    LanguageInfo(code="zh-TW", name="중국어 번체", group="chinese-traditional", core=True),
    LanguageInfo(code="es", name="스페인어", group="latin"),
    LanguageInfo(code="fr", name="프랑스어", group="latin"),
    LanguageInfo(code="de", name="독일어", group="latin"),
    LanguageInfo(code="pt", name="포르투갈어", group="latin"),
    LanguageInfo(code="it", name="이탈리아어", group="latin"),
    LanguageInfo(code="ru", name="러시아어", group="cyrillic"),
    LanguageInfo(code="ar", name="아랍어", group="arabic"),
    LanguageInfo(code="th", name="태국어", group="thai"),
    LanguageInfo(code="vi", name="베트남어", group="latin"),
    LanguageInfo(code="hi", name="힌디어", group="devanagari"),
]


# For prompts: models follow English instructions most reliably.
LANGUAGE_NAMES = {
    "ko": "Korean",
    "en": "English",
    "ja": "Japanese",
    "zh": "Simplified Chinese",
    "zh-TW": "Traditional Chinese",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "it": "Italian",
    "ru": "Russian",
    "ar": "Arabic",
    "th": "Thai",
    "vi": "Vietnamese",
    "hi": "Hindi",
}
