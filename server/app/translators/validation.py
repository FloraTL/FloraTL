from __future__ import annotations

import re

from app.core.languages import LANGUAGES

KANA, HANGUL = "ぁ-んァ-ン", "가-힣"
CJK = f"{KANA}㐀-䶿一-鿿々〆ヶ"
# Letters that a translation into a script cannot hold. Chinese shares its characters with Japanese,
# and Japanese comes from Chinese or English here, so only kana and nothing tells them apart.
FOREIGN = {script: re.compile(f"[{letters}]") for script, letters in {
    "korean": CJK, "chinese": KANA, "chinese-traditional": KANA, **dict.fromkeys(("latin", "cyrillic", "arabic", "thai", "devanagari"), CJK + HANGUL),
}.items()}


def has_target_script_violation(source: str, target: str, translated: str) -> bool:
    """Whether letters of the original were left in the translation, or it has a broken one."""
    if "\ufffd" in translated and "\ufffd" not in source:
        return True
    foreign = FOREIGN.get(LANGUAGES[target].script) if target in LANGUAGES else None
    return bool(foreign and foreign.search(source) and foreign.search(translated))
