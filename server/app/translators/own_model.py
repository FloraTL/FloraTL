"""A model that the user brought, about which nothing is known.

Models follow instructions to a different degree. Some translate a whole page with its
markers, some only one text, and some translate the instructions as well. Two short
sentences show before the first page which way of asking works.
"""
from __future__ import annotations

import logging
import re

from app.core.errors import ProviderError
from app.models.schemas import TranslationItem, TranslationResult
from app.translators.base import LANGUAGE_NAMES
from app.translators.ollama import (
    LARGE_CONTEXT, SMALL_CONTEXT, SMALL_CONTEXT_CHARACTERS, TRANSLATEGEMMA_BATCH_SIZE, OllamaProvider,
)
from app.translators.segments import is_usable

logger = logging.getLogger(__name__)
SAMPLES = {
    "ja": ("おはようございます。", "傘を忘れないでね。"), "en": ("Good morning.", "Don't forget your umbrella."),
    "zh": ("早上好。", "别忘了带伞。"), "ko": ("좋은 아침이에요.", "우산 잊지 마."),
}
# Longer is an explanation, or the translated instructions.
LONGEST_SAMPLE = 60
# An answer in another script is no translation, for example an English greeting.
SCRIPTS = {"ko": "[가-힣]", "ja": "[ぁ-ヺ一-鿿]", "zh": "[一-鿿]"}
# The size of the batch, and whether anything is asked for besides the translation.
WAYS = ((TRANSLATEGEMMA_BATCH_SIZE, True), (1, True), (1, False))


class OwnModelProvider(OllamaProvider):
    def __init__(self, base_url: str, model: str, timeout: float = 90):
        super().__init__(base_url, model, timeout)
        self._instructs = True
        self._tried: set[tuple[str, str]] = set()

    def _model_options(self, characters: int = 0) -> dict[str, int]:
        small = characters <= SMALL_CONTEXT_CHARACTERS + 9 * TRANSLATEGEMMA_BATCH_SIZE
        return {"num_ctx": SMALL_CONTEXT if small else LARGE_CONTEXT, "num_batch": 128}

    def _question(
        self, text: str, source: str, target: str, markers: bool, strict: bool, glossary: dict[str, str] | None,
    ) -> str:
        if self._instructs:
            return self._hy_mt3_prompt(text, target, markers, strict, glossary)
        language = LANGUAGE_NAMES.get(self._detect_source_language(text) if source == "auto" else source, source)
        return f"Translate the following {language} text into {LANGUAGE_NAMES.get(target, target)}:\n{text}"

    async def translate_batch(self, items, source_language, target_language, on_text=None) -> list[TranslationResult]:
        source = self._detect_source_language("".join(item.text for item in items)) if source_language == "auto" else source_language
        pair = (source[:2], target_language)
        if pair not in self._tried:
            await self._try(*pair)
            self._tried.add(pair)
        return await self._translate_with_translategemma(items, source_language, target_language, on_text)

    async def _try(self, source: str, target: str) -> None:
        items = [TranslationItem(id=str(number), text=text) for number, text in enumerate(SAMPLES.get(source, SAMPLES["en"]))]
        for self.largest_batch, self._instructs in WAYS:
            results = await self._translate_with_translategemma(items, source, target)
            asked = self.last_batch_metrics["requests"]
            # A page that had to be asked for again text by text is quicker without the page.
            if asked <= (1 if self.largest_batch > 1 else len(items)) and all(
                result.success and len(result.translated_text) <= LONGEST_SAMPLE and is_usable(result.source_text, result.translated_text, target)
                and re.search(SCRIPTS.get(target[:2], "."), result.translated_text)
                for result in results
            ):
                logger.info("%s: batches of %d, instructions %s", self.model_name, self.largest_batch, self._instructs)
                return
        raise ProviderError("unsupported_model", "이 모델은 번역 요청에 맞게 답하지 않아 쓸 수 없습니다. 앱의 번역 설정에서 다른 모델을 고르세요.", 422)
