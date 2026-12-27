from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class ServiceError(Exception):
    code: str
    message: str
    status_code: int = 503
    detail: dict | None = None

    def __str__(self) -> str:
        return self.message


class ProviderError(ServiceError):
    pass


class TranslationOffError(ServiceError):
    """The user has turned translation off, so nothing may load a model."""

    def __init__(self):
        super().__init__("translation_off", "번역을 꺼 두었습니다. 팝업이나 PC 프로그램에서 번역을 다시 켜 주세요.", 409)


class OCRUnavailableError(ServiceError):
    pass

