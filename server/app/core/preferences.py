from __future__ import annotations

import asyncio
import json
from pathlib import Path

from app.core import reading_settings
from app.core.interface import language
from app.core.languages import TARGETS

DEFAULTS = {"auto_update_enabled": False, "translation_enabled": True, "idle_release_enabled": True}
# How long a pause may be before the models are freed, in seconds. Opening them
# again takes 15 seconds and more, and reading one page often takes two minutes.
IDLE_CHOICES = (90, 300, 900)


class RuntimePreferences:
    """Small, atomic store for settings that may change while the server is running."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = asyncio.Lock()
        self._values: dict[str, bool] = dict(DEFAULTS)
        # Only what was chosen, so that a value nobody chose can still come from Chrome.
        self._reading: dict[str, object] = {}
        self._reading_imported = False
        # None until it is chosen in the window.
        self.idle_release_seconds: int | None = None

    async def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() and language() in TARGETS:
            # Only the first time: whoever changes the language of the app later may still read in the same one.
            await self.set_reading({"targetLanguage": language()})
        await asyncio.to_thread(self.load)

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            values = json.loads(self.path.read_text(encoding="utf-8"))
            self._values.update({name: values[name] for name in DEFAULTS if isinstance(values.get(name), bool)})
            seconds = values.get("idle_release_seconds")
            self.idle_release_seconds = seconds if seconds in IDLE_CHOICES else None
            self._reading = reading_settings.only_valid(values.get("reading"))
            self._reading_imported = values.get("reading_imported") is True
        except (OSError, json.JSONDecodeError, AttributeError):
            # A corrupt preference file must not prevent the local server from starting.
            self._values = dict(DEFAULTS)

    @property
    def auto_update_enabled(self) -> bool:
        return self._values["auto_update_enabled"]

    @property
    def translation_enabled(self) -> bool:
        """Whether translating may load models; off until the user turns it on again."""
        return self._values["translation_enabled"]

    @property
    def idle_release_enabled(self) -> bool:
        """Whether a short pause frees the models, instead of keeping them for the next page."""
        return self._values["idle_release_enabled"]

    async def set_idle_release(self, enabled: bool, seconds: int | None = None) -> None:
        async with self._lock:
            self._values["idle_release_enabled"] = enabled
            self.idle_release_seconds = seconds or self.idle_release_seconds
            await self._store()

    async def set_auto_update_enabled(self, enabled: bool) -> None:
        await self._set("auto_update_enabled", enabled)

    async def set_translation_enabled(self, enabled: bool) -> None:
        await self._set("translation_enabled", enabled)

    async def _set(self, name: str, value: bool) -> None:
        async with self._lock:
            self._values[name] = value
            await self._store()

    async def _store(self) -> None:
        payload = json.dumps(
            {**self._values, "idle_release_seconds": self.idle_release_seconds, "reading": self._reading, "reading_imported": self._reading_imported}, ensure_ascii=False, indent=2)
        temporary = self.path.with_suffix(".tmp")
        await asyncio.to_thread(temporary.write_text, payload, encoding="utf-8")
        await asyncio.to_thread(temporary.replace, self.path)

    @property
    def reading(self) -> dict[str, object]:
        return {**reading_settings.DEFAULTS, **self._reading}

    @property
    def reading_imported(self) -> bool:
        """Whether the settings that earlier versions kept in Chrome have arrived."""
        return self._reading_imported

    async def set_reading(self, values: dict[str, object]) -> None:
        async with self._lock:
            self._reading.update(values)
            await self._store()

    async def import_reading(self, values: dict[str, object]) -> None:
        """Take over Chrome's settings once; what was already chosen in the window stays."""
        async with self._lock:
            if self._reading_imported:
                return
            merged = {**values, **self._reading}
            if reading_settings.lacks_consent({**reading_settings.DEFAULTS, **merged}):
                merged.pop("provider", None)
            self._reading, self._reading_imported = merged, True
            await self._store()

    def public_status(self) -> dict[str, object]:
        return {"autoUpdateEnabled": self.auto_update_enabled}
