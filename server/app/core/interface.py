"""The texts that the user reads, in the language the user chose.

Every file in ``locales`` is one language; adding a file adds the language. The
window and the engine are two processes. Both read the choice from the same small
file, so neither has to tell the other.
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import sys
from functools import cache
from pathlib import Path

USUAL = "en"
# Whether the translations change their language together with the interface.
FOLLOW = ("ask", "always", "never")
_choice: Path | None = None
_read: tuple[object, str] = (None, "")


def folder() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS")) / "source" / "locales"
    return Path(__file__).resolve().parents[3] / "locales"


@cache
def locales() -> dict[str, dict]:
    return {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder().glob("*.json"), key=lambda path: path.stem)}


def nearest(tag: str) -> str:
    """The language for a name such as ``en-US`` or ``zh-Hant-HK``; English when there is none."""
    known = {start.lower(): code for code, texts in locales().items() for start in (code, *texts["language"].get("also", ()))}
    parts = tag.replace("_", "-").lower().split("-")
    return next((known[start] for end in range(len(parts), 0, -1) if (start := "-".join(parts[:end])) in known), USUAL)


def language_of_windows() -> str:
    if told := os.environ.get("WIT_LANGUAGE"):
        return told
    name = ctypes.create_unicode_buffer(85)
    try:
        kernel = ctypes.WinDLL("kernel32")
        kernel.LCIDToLocaleName(kernel.GetUserDefaultUILanguage(), name, len(name), 0)
    except (AttributeError, OSError):
        pass
    return name.value


def keep_in(file: Path) -> None:
    """Where the choice is stored."""
    global _choice, _read
    _choice, _read = file, (None, "")


def _stored() -> dict:
    try:
        values = json.loads(_choice.read_text(encoding="utf-8")) if _choice else {}
        return values if isinstance(values, dict) else {}
    except (OSError, ValueError):
        return {}


def language() -> str:
    """The other process may have changed it a moment ago."""
    global _read
    try:
        state = _choice.stat() if _choice else None
        seen: object = (state.st_mtime_ns, state.st_size) if state else ""
    except OSError:
        seen = ""
    if _read[0] != seen:
        chosen = _stored().get("language")
        _read = (seen, chosen if chosen in locales() else nearest(language_of_windows()))
    return _read[1]


def _store(**values: str) -> None:
    assert _choice is not None
    _choice.parent.mkdir(parents=True, exist_ok=True)
    temporary = _choice.with_suffix(".tmp")
    temporary.write_text(json.dumps({**_stored(), **values}), encoding="utf-8")
    temporary.replace(_choice)


def choose(code: str, **more: str) -> None:
    if code not in locales():
        raise ValueError(f"No such language: {code}")
    _store(language=code, **more)


def translations_follow() -> str:
    kept = _stored().get("translations")
    return kept if kept in FOLLOW else FOLLOW[0]


def let_translations_follow(choice: str) -> None:
    if choice not in FOLLOW:
        raise ValueError(f"No such choice: {choice}")
    _store(translations=choice)


def follow_setup(file: Path) -> None:
    """Take the language of the setup program, once each time another one was chosen there.

    An update names the same language again, which must not undo a change made in the window.
    """
    try:
        chosen = nearest(file.read_text(encoding="utf-8-sig").strip())
    except (OSError, UnicodeDecodeError):
        return
    if _stored().get("setup") != chosen:
        choose(chosen, setup=chosen)


def _is_group(value: object) -> bool:
    """Texts by their names, not the forms of one text for different numbers."""
    return isinstance(value, dict) and not value.keys() <= {"zero", "one", "two", "few", "many", "other"}


def _over(base: dict, texts: dict) -> dict:
    return {**base, **{key: _over(base[key], value) if _is_group(value) and _is_group(base.get(key)) else value for key, value in texts.items()}}


@cache
def _section(name: str, code: str) -> dict:
    known = locales()
    return _over(known[USUAL].get(name, {}), known.get(code, {}).get(name, {}))


def section(name: str, code: str = "") -> dict:
    """All texts of one part, in English where a language lacks one."""
    return _section(name, code or language())


def names() -> list[dict[str, str]]:
    """The languages of the interface, each by its own name."""
    return [{"code": code, "name": texts["language"]["name"]} for code, texts in locales().items()]


def _filled(key: str, code: str, values: dict[str, object]) -> str:
    text = section("messages", code)
    for part in key.split("."):
        text = text.get(part) if isinstance(text, dict) else None  # type: ignore[assignment]
    # What is no name of a text is a text itself.
    if not isinstance(text, str):
        return key
    return re.sub(r"\{(\w+)\}", lambda found: str(values.get(found[1], "")), text)


def say(key: str, **values: object) -> str:
    """The message ``key`` of ``locales`` in the user's language."""
    return _filled(key, "", values)


def in_english(key: str, **values: object) -> str:
    """The same for logs, which are read by whoever looks for an error."""
    return _filled(key, USUAL, values)
