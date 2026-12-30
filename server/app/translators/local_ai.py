"""The local translator: a usual model, and another one for a language where the user wants it.

A page is translated by one model as a whole, chosen from its own text.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable

from app.core.local_model import LOCAL_MODELS
from app.core.reading_settings import USUAL_MODEL
from app.translators.ollama import OllamaProvider
from app.translators.own_model import OwnModelProvider

_KANA = re.compile(r"[ぁ-ゖァ-ヺ]")
_KANJI = re.compile(r"[㐀-䶿一-鿿々]")
_LATIN = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")
# Sound effects often stay in Japanese on an English page. The same share as in ocr/latin_lines.py.
JAPANESE_SHARE = 0.1
# So many kanji without any kana are Chinese.
CHINESE_KANJI = 30
# What a model needs on the GPU besides its file, measured with the known ones (see core/warm_models.py).
BESIDES_FILE_MIB = 350
OWN_MODEL = {"ja": "localModelJa", "en": "localModelEn", "zh": "localModelZh"}


def is_japanese(text: str) -> bool | None:
    """None when only kanji are there, which Chinese has too."""
    kana, kanji, latin = (len(pattern.findall(text)) for pattern in (_KANA, _KANJI, _LATIN))
    if kana + kanji <= JAPANESE_SHARE * (kana + kanji + latin):
        return False
    return True if kana else None


class LocalAIProvider(OllamaProvider):
    """``self`` is the usual model. ``settings`` has the user's choices (see reading_settings.py)."""

    def __init__(self, base_url: str, model: str, timeout: float = 90,
                 settings: Callable[[], dict[str, object]] = dict):
        super().__init__(base_url, model, timeout)
        self._settings = settings
        # Each of these knows only its own model, for unloading.
        names = dict.fromkeys(name for name in (model, *(known.name for known in LOCAL_MODELS.values())) if name)
        self.alone = {name: OllamaProvider(base_url, name, timeout) for name in names}
        # The desktop program looks on the disk, so that a stored page needs no Ollama.
        self.has_model: Callable[[str], bool] = lambda name: True
        # Models that the user brought, by name with the size of their file. They come and go while the engine runs.
        self.own_models: Callable[[], dict[str, int]] = dict
        self._last = ""

    def _learn(self) -> None:
        for name, size in self.own_models().items():
            if name not in self.alone:
                made = (OwnModelProvider if name.startswith("own:") else OllamaProvider)(self.base_url, name, self.timeout)
                made.mib = size // 1024**2 + BESIDES_FILE_MIB
                self.alone[name] = made

    def _language(self, text: str) -> str:
        found = is_japanese(text)
        if found is None:
            if len(_KANJI.findall(text)) < CHINESE_KANJI and self._last == "ja":
                return "ja"
            return "zh"
        return "ja" if found else "en"

    def _choose(self, language: str, target: str) -> OllamaProvider:
        """The model for this language, or the next best one that is installed."""
        self._learn()
        settings = self._settings()
        usual = str(settings.get("localModel") or self.model_name)
        own = str(settings.get(OWN_MODEL.get(language[:2], "")) or "")
        order = (own if own != USUAL_MODEL else usual, usual, self.model_name, *self.alone)
        name = next((name for name in order if name in self.alone and self.has_model(name)), self.model_name)
        return self if name == self.model_name else self.alone[name]

    @property
    def has_any_model(self) -> bool:
        self._learn()
        return any(map(self.has_model, self.alone))

    def expected(self, source: str, target: str) -> OllamaProvider:
        """The model that a page will probably need, before its text is known."""
        return self._choose((self._last or "ja") if source == "auto" else source, target)

    def for_page(self, texts: Iterable[str], source: str, target: str) -> OllamaProvider:
        self._last = self._language("".join(texts)) if source == "auto" else source[:2]
        return self._choose(self._last, target)

    def _is_configured_model(self, model: dict) -> bool:
        return (model.get("name") or model.get("model")) in self.alone

    async def _unload(self, others_than: str = "", wait_timeout: float = 15.0) -> bool:
        done = True
        # One question is enough when nothing is loaded.
        if await self.is_loaded():
            for name, provider in self.alone.items():
                if name != others_than and await provider.is_loaded():
                    done = await provider.unload_model(wait_timeout) and done
        return done

    async def unload_model(self, wait_timeout: float = 15.0) -> bool:
        """Unload whichever of the models is loaded."""
        return await self._unload(wait_timeout=wait_timeout)

    async def keep_only(self, wanted: OllamaProvider) -> None:
        """Free any other model first, so that what is free is known before this one is loaded."""
        await self._unload(others_than=wanted.model_name)
