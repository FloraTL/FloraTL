"""How pages are translated. The user changes these in the window; Chrome reads them.

The names are those the extension uses, so that it can keep a copy as it is.
"""
from __future__ import annotations

import re
from collections.abc import Callable

from app.core.languages import SOURCES, TARGETS
from app.core.local_model import LOCAL_MODELS, OWN_MODEL_NAME

# "gemini" was the API with a key, up to 0.5.6. The subscription is another agreement, so it has another name.
CLOUD_SERVICES = ("chatgpt", "antigravity")
PROVIDERS = ("libretranslate", "ollama", *CLOUD_SERVICES)

# The value of a language that has no local model of its own.
USUAL_MODEL = "default"
_LOCAL = tuple(model.name for model in LOCAL_MODELS.values())

DEFAULTS: dict[str, object] = {
    "provider": "ollama", "sourceLanguage": "auto", "targetLanguage": "ko", "readingDirection": "ltr",
    # What the services offer is asked when they are connected. Without an effort the service decides.
    "chatgptModel": "", "chatgptEffort": "",
    "antigravityModel": "", "antigravityEffort": "medium",
    # Local models: the usual one, and those for one source language. Empty takes what is recommended.
    "localModel": "", "localModelJa": "", "localModelEn": "", "localModelZh": "",
    "fallbackEnabled": False, "continueOnPageTurn": True, "freshForgetsNames": False, "mangaMode": True, "minConfidence": 0.35,
    # Writing outside the balloons: sound effects, signs and what is written on the artwork.
    "backgroundText": "large",
    # Sound effects drawn on the artwork of Japanese pages; those in a balloon are always translated.
    "soundEffects": False,
    # Japanese idioms and set lines from a dictionary (translators/set_phrases.py); clearly better and no slower in a comparison.
    "setPhrases": True,
    # Whether the artwork behind erased letters is redrawn by the model, or only filled from the colours beside it.
    "restoreBackground": True,
    # Services the user agreed to send recognized text to, each asked separately.
    "cloudConsents": [], "autoTranslateDomains": [],
    # Letters of the translation; the empty name is the usual font.
    "font": "", "fontScale": 100, "fontBold": True,
}


def _one_of(*choices: str) -> Callable[[object], bool]:
    return lambda value: isinstance(value, str) and value in choices


def _list_of(valid: Callable[[object], bool], longest: int) -> Callable[[object], bool]:
    return lambda value: isinstance(value, list) and len(value) <= longest and all(map(valid, value))


def _matches(pattern: str) -> Callable[[object], bool]:
    return lambda value: isinstance(value, str) and re.fullmatch(pattern, value) is not None


def _is_model(*others: str) -> Callable[[object], bool]:
    """One of this app's models, or one that the user brought."""
    return lambda value: isinstance(value, str) and (value in (*others, *_LOCAL) or OWN_MODEL_NAME.fullmatch(value) is not None)


def _is_flag(value: object) -> bool:
    return isinstance(value, bool)


_VALID: dict[str, Callable[[object], bool]] = {
    "provider": _one_of(*PROVIDERS),
    # The model is an argument of a program, so it must not look like an option.
    "chatgptModel": _matches(r"[A-Za-z0-9._:-]{0,100}"), "chatgptEffort": _matches(r"[a-z]{0,20}"),
    "antigravityModel": _matches(r"([A-Za-z0-9][A-Za-z0-9._-]{0,99})?"), "antigravityEffort": _matches(r"[a-z]{0,20}"), "sourceLanguage": _one_of("auto", *SOURCES),
    "targetLanguage": _one_of(*TARGETS), "readingDirection": _one_of("ltr", "rtl"),
    "localModel": _is_model(""), **{f"localModel{language}": _is_model("", USUAL_MODEL) for language in ("Ja", "En", "Zh")},
    "fallbackEnabled": _is_flag, "continueOnPageTurn": _is_flag, "freshForgetsNames": _is_flag, "mangaMode": _is_flag, "restoreBackground": _is_flag, "soundEffects": _is_flag, "setPhrases": _is_flag,
    "backgroundText": _one_of("all", "large", "none"),
    "minConfidence": lambda value: isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1,
    "font": _matches(r"[a-z0-9-]{0,40}"), "fontBold": _is_flag,
    "fontScale": lambda value: isinstance(value, int) and not isinstance(value, bool) and 80 <= value <= 120,
    "cloudConsents": _list_of(_one_of(*CLOUD_SERVICES), len(CLOUD_SERVICES)),
    "autoTranslateDomains": _list_of(_matches(r"[^\s/]{1,253}"), 1000),
}


def is_valid(name: str, value: object) -> bool:
    return name in _VALID and _VALID[name](value)


def only_valid(values: object) -> dict[str, object]:
    """What can be used of a file or of an older extension's settings."""
    if not isinstance(values, dict):
        return {}
    if isinstance(values.get("cloudConsents"), list):
        # A service that is gone, such as Codex, must not take the other agreements with it.
        values = {**values, "cloudConsents": [service for service in values["cloudConsents"] if service in CLOUD_SERVICES]}
    return {name: value for name, value in values.items() if is_valid(name, value)}


def lacks_consent(settings: dict[str, object]) -> bool:
    """Whether the chosen service would receive text without the user's agreement."""
    service = str(settings["provider"])
    return service in CLOUD_SERVICES and service not in settings["cloudConsents"]  # type: ignore[operator]
