from __future__ import annotations

import re

import httpx

from app.core.errors import ProviderError
from app.models.schemas import ProviderStatus, TranslationItem, TranslationResult


def normalize_translation_text(text: str) -> str:
    """Join OCR whitespace inside CJK text while preserving spaces used by Latin text."""
    cjk = r"가-힣ぁ-んァ-ン一-龯"
    return re.sub(rf"(?<=[{cjk}])\s+(?=[{cjk}])", "", text).strip()


def detected_source(items: list[TranslationItem], requested: str) -> str:
    if requested != "auto":
        return requested
    combined = "".join(item.text for item in items)
    if any("ぁ" <= char <= "ヿ" for char in combined):
        return "ja"
    if any("가" <= char <= "힣" for char in combined):
        return "ko"
    if any("一" <= char <= "龯" for char in combined):
        return "zh"
    return "auto"


class LibreTranslateProvider:
    provider_id = "libretranslate"
    display_name = "LibreTranslate"
    model_name = "libretranslate"

    def __init__(self, base_url: str, timeout: float = 45):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    async def health_check(self) -> ProviderStatus:
        try:
            async with httpx.AsyncClient(timeout=3) as client:
                response = await client.get(f"{self.base_url}/languages")
                response.raise_for_status()
            return ProviderStatus(provider_id=self.provider_id, display_name=self.display_name, status="ready", message="Ready")
        except (httpx.ConnectError, httpx.ConnectTimeout):
            return ProviderStatus(provider_id=self.provider_id, display_name=self.display_name, status="not_running", message="Not running")
        except Exception:
            return ProviderStatus(provider_id=self.provider_id, display_name=self.display_name, status="unavailable", message="No connection")

    async def translate_batch(self, items: list[TranslationItem], source_language: str, target_language: str) -> list[TranslationResult]:
        normalized = [normalize_translation_text(item.text) for item in items]
        payload = {"q": normalized, "source": detected_source(items, source_language), "target": target_language, "format": "text"}
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(f"{self.base_url}/translate", json=payload)
            if response.status_code == 400:
                raise ProviderError("missing_language", "local.libreLanguage", 422)
            response.raise_for_status()
            body = response.json()
            translated = body.get("translatedText", [])
            if isinstance(translated, str):
                translated = [translated]
            if len(translated) != len(items):
                raise ProviderError("invalid_response", "local.failed", service="LibreTranslate")
            return [TranslationResult(id=item.id, source_text=item.text, translated_text=str(value)) for item, value in zip(items, translated)]
        except ProviderError:
            raise
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise ProviderError("not_running", "local.notRunning", service="LibreTranslate") from exc
        except httpx.TimeoutException as exc:
            raise ProviderError("unavailable", "local.timeout", 504, service="LibreTranslate") from exc
        except httpx.HTTPError as exc:
            raise ProviderError("unavailable", "local.failed", service="LibreTranslate") from exc
