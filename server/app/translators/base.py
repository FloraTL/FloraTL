from __future__ import annotations

from typing import Protocol

from app.models.schemas import ProviderStatus, TranslationItem, TranslationResult


class TranslatorProvider(Protocol):
    provider_id: str
    display_name: str
    model_name: str

    async def health_check(self) -> ProviderStatus: ...
    async def translate_batch(self, items: list[TranslationItem], source_language: str, target_language: str) -> list[TranslationResult]: ...
