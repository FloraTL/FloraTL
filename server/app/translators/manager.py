from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from app.cache.sqlite_cache import SQLiteCache
from app.core.errors import ProviderError, ServiceError
from app.models.schemas import CLOUD_RECIPIENTS, ProviderId, TranslationItem, TranslationResult
from app.translators.base import TranslatorProvider
from app.translators.split_words import divide_results, join_split_words
from app.translators.validation import has_target_script_violation


logger = logging.getLogger(__name__)
PROMPT_VERSION = "translation-v7-work-glossary"


def item_version(item):
    return PROMPT_VERSION + json.dumps([item.glossary_scope, item.glossary, item.context], ensure_ascii=False, sort_keys=True)


def names_missing(item, text, target, confirmed_only=False):
    # English in a balloon may be all capitals.
    capitals = target == "en"
    return any(
        value not in text and not (capitals and value.casefold() in text.casefold()) for key, value in item.glossary.items()
        if key in item.text and not (confirmed_only and key in item.unconfirmed_names))


def local_fallbacks(provider_id: str) -> list[str]:
    """Consent covers one recipient, so a failure never sends text to another one."""
    if provider_id in CLOUD_RECIPIENTS:
        return ["ollama", "libretranslate"]
    return ["libretranslate"] if provider_id == "ollama" else []


class TranslatorManager:
    def __init__(self, providers: dict[str, TranslatorProvider], cache: SQLiteCache):
        self.providers = providers
        self.cache = cache
        self.start_fallback: Callable[[str], Awaitable[None]] | None = None

    async def translate(self, provider_id: ProviderId, items: list[TranslationItem], source: str, target: str, fallback_enabled: bool, on_text: Callable[[str, str], None] | None = None, *, fresh: bool = False, earlier: Sequence[tuple[str, str]] = ()) -> tuple[str, list[TranslationResult]]:
        items, words = join_split_words(items, target)
        if words and on_text:
            show = on_text

            def on_text(item_id: str, text: str) -> None:
                word = words.get(item_id)
                for part, value in zip((word.first, word.second), word.divide(text)) if word else [(None, text)]:
                    show(part.id if part else item_id, value)

        candidates = [provider_id] + (local_fallbacks(provider_id) if fallback_enabled else [])
        last_error: ProviderError | None = None
        for candidate in candidates:
            try:
                if candidate != provider_id and self.start_fallback:
                    await self.start_fallback(candidate)
                results = await self._translate_cached(candidate, items, source, target, on_text, fresh, earlier)
                return candidate, divide_results(results, words)
            except ProviderError as exc:
                last_error = last_error or exc
            except (ServiceError, OSError, RuntimeError) as exc:
                # A fallback that cannot start must not hide the first problem.
                if last_error is None:
                    raise
                logger.warning("Fallback %s is not available: %s", candidate, exc)
        assert last_error is not None
        raise last_error

    def _provider(self, provider_id: str, items: list[TranslationItem], source: str, target: str) -> TranslatorProvider:
        """The local translator has a model of its own for Japanese; the whole page decides."""
        provider = self.providers[provider_id]
        for_page = getattr(provider, "for_page", None)
        return for_page([item.text for item in items], source, target) if for_page else provider

    async def is_fully_cached(
        self,
        provider_id: ProviderId,
        items: list[TranslationItem],
        source: str,
        target: str,
    ) -> bool:
        """Return whether the primary provider can answer without being started."""
        items, _ = join_split_words(items, target)
        provider = self._provider(provider_id, items, source, target)
        keys = [
            self.cache.translation_key(
                provider_id,
                provider.model_name,
                source,
                target,
                item.text,
                item_version(item),
            )
            for item in items
        ]
        cached = await self.cache.get_translations(keys)
        return all(
            key in cached and not has_target_script_violation(item.text, target, cached[key]) and not names_missing(item, cached[key], target, confirmed_only=True)
            for item, key in zip(items, keys)
        )

    async def _translate_cached(self, provider_id: str, items: list[TranslationItem], source: str, target: str, on_text: Callable[[str, str], None] | None = None, fresh: bool = False, earlier: Sequence[tuple[str, str]] = ()) -> list[TranslationResult]:
        provider = self._provider(provider_id, items, source, target)
        results: dict[str, TranslationResult] = {}
        missing: list[TranslationItem] = []
        keyed_items = [
            (
                item,
                self.cache.translation_key(
                    provider_id,
                    provider.model_name,
                    source,
                    target,
                    item.text,
                    item_version(item),
                ),
            )
            for item in items
        ]
        cached = {} if fresh else await self.cache.get_translations([key for _, key in keyed_items])
        for item, key in keyed_items:
            value = cached.get(key)
            if value is None or has_target_script_violation(item.text, target, value) or names_missing(item, value, target, confirmed_only=True):
                missing.append(item)
            else:
                results[item.id] = TranslationResult(id=item.id, source_text=item.text, translated_text=value, cached=True)
                if on_text:
                    on_text(item.id, value)
        if missing:
            by_id = {item.id: item for item in missing}

            def early(item_id: str, text: str) -> None:
                item = by_id[item_id]
                if not names_missing(item, text, target) and not has_target_script_violation(item.text, target, text):
                    on_text(item_id, text)

            streaming = {"on_text": early} if on_text and getattr(provider, "streams_text", False) else {}
            # Not part of the key: it settles the tone of a page once.
            told = {"earlier": earlier} if earlier and getattr(provider, "uses_earlier_lines", False) else {}
            translated = await provider.translate_batch(missing, source, target, **streaming, **told)
            cache_values: list[tuple[str, str, str]] = []
            for result in translated:
                item = by_id[result.id]
                if result.success and names_missing(item, result.translated_text, target):
                    retry = (await provider.translate_batch([item], source, target))[0]
                    if retry.success or names_missing(item, result.translated_text, target, confirmed_only=True):
                        result = retry
                    if names_missing(item, result.translated_text, target, confirmed_only=True):
                        result = result.model_copy(update={'success': False, 'error': 'A confirmed name is missing'})
                if result.success and has_target_script_violation(result.source_text, target, result.translated_text):
                    result = result.model_copy(update={
                        "success": False,
                        "error": "Letters of the original were left",
                    })
                results[result.id] = result
                if result.success:
                    key = self.cache.translation_key(provider_id, provider.model_name, source, target, result.source_text, item_version(item))
                    cache_values.append((key, provider_id, result.translated_text))
            await self.cache.put_translations(cache_values)
        return [results[item.id] for item in items]
