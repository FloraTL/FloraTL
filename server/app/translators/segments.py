"""One request per page: every balloon carries a ``[[#n]]`` marker.

Shared by the providers that send a page as marked text, so that they agree on
when a balloon is complete and which answers must not be shown.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from app.core.kana import finish_hangul
from app.models.schemas import TranslationItem
from app.translators.validation import has_target_script_violation


SEGMENT_MARKER = re.compile(
    r"(?:\[\[\s*#\s*(\d+)\s*\]\]|(?:\[\[\s*|\[\s*)WIT[\s_-]*(\d+)(?:\s*\]\]|\s*\]))\s*[:：]?", re.IGNORECASE)
HONORIFICS = {"ちゃん": "짱", "くん": "군", "さん": "씨", "さま": "님", "様": "님"}


def marked(items: Sequence[TranslationItem]) -> str:
    return "\n".join(f"[[#{index}]] {item.text}" for index, item in enumerate(items))


def earlier_message(lines: Sequence[tuple[str, str]]) -> str:
    """What was said last, for its tone only."""
    said = "\n".join(f"{source} => {text}" for source, text in lines).replace("[[", "[").replace("]]", "]")
    return ("The page before ended with these lines and translations. Where the same people go on talking, keep "
            f"the spelling of names and how politely they speak. Do not translate or repeat these lines:\n{said}")


def normalized(text: str, target: str) -> str:
    if target == "ko":
        for source, replacement in HONORIFICS.items():
            text = text.replace(source, replacement)
        text = finish_hangul(text)
    return text.strip()


def is_untranslated(source: str, translated: str, target: str) -> bool:
    return (target == "ko" and bool(re.search(r"[ぁ-んァ-ン一-龯]", source))
            and re.sub(r"\s", "", source) == re.sub(r"\s", "", translated))


def is_usable(source: str, translated: str, target: str) -> bool:
    return (bool(translated) and not is_untranslated(source, translated, target)
            and not has_target_script_violation(source, target, translated))


def _index(match: re.Match[str]) -> int:
    return int(match.group(1) or match.group(2))


def report_finished(
    text: str, items: Sequence[TranslationItem], target: str, finished: set[int], on_text: Callable[[str, str], None],
) -> None:
    """Report segments of a growing answer; one is complete once the next marker follows."""
    matches = list(SEGMENT_MARKER.finditer(text))
    for match, following in zip(matches[len(finished):], matches[len(finished) + 1:]):
        index = _index(match)
        value = normalized(text[match.end():following.start()], target)
        repeated = index in finished
        finished.add(index)
        if not repeated and index < len(items) and is_usable(items[index].text, value, target):
            on_text(items[index].id, value)


def parse_segments(text: str, count: int, complete: bool = True) -> dict[int, str]:
    """Split a finished answer. Doubtful segments are left out, never guessed."""
    matches = list(SEGMENT_MARKER.finditer(text))
    parsed: dict[int, str] = {}
    invalid: set[int] = set()
    for position, match in enumerate(matches):
        last = position + 1 == len(matches)
        index = _index(match)
        if index >= count:
            invalid.update(range(count))
            continue
        if index in parsed or (last and not complete):
            invalid.add(index)
        parsed[index] = text[match.end():len(text) if last else matches[position + 1].start()].strip()
    return {index: value for index, value in parsed.items() if index not in invalid}
