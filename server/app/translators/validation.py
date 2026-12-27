from __future__ import annotations

import re


JAPANESE_OR_CJK_SCRIPT = re.compile(r"[ぁ-んァ-ン㐀-䶿一-鿿々〆ヶ]")


def has_target_script_violation(source: str, target: str, translated: str) -> bool:
    """Reject untranslated Japanese/CJK glyphs in a requested Korean result."""
    return (
        target == "ko"
        and bool(JAPANESE_OR_CJK_SCRIPT.search(source))
        and bool(JAPANESE_OR_CJK_SCRIPT.search(translated))
    )
