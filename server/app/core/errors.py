from __future__ import annotations

from app.core.interface import in_english, say


class ServiceError(Exception):
    """``text`` names a message of ``locales`` and ``values`` fill it. The user reads it in their language, logs hold English."""

    def __init__(self, code: str, text: str, status_code: int = 503, detail: dict | None = None, **values: object):
        super().__init__(code, text)
        self.code, self.text, self.status_code, self.detail, self.values = code, text, status_code, detail, values

    @property
    def message(self) -> str:
        return say(self.text, **self.values)

    def __str__(self) -> str:
        return in_english(self.text, **self.values)


class ProviderError(ServiceError):
    pass


class TranslationOffError(ServiceError):
    """The user has turned translation off, so nothing may load a model."""

    def __init__(self):
        super().__init__("translation_off", "translationOff", 409)


class OCRUnavailableError(ServiceError):
    pass
