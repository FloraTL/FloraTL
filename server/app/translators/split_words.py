"""Translate a word that is spoken across two balloons: きょう… / りょく？ (協力).

Either half means something else on its own ("today"), so the word is sent once
in place of its first half and its translation is divided between the balloons.
Most neighbouring kana balloons are separate words. They are joined only if
together they are the reading of a kanji word that was used shortly before.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from app.core.kana import hiragana
from app.models.schemas import TranslationItem, TranslationResult
from app.ocr.speech_reader import default_model_dir

READINGS_FILENAME = "kanji_readings.txt"
# Someone who repeats a word does it at once.
BALLOONS_BEFORE = 6
_HALF = re.compile(r"[…・‥\s]*(?P<kana>[ぁ-んァ-ヴー]{1,6}?)(?P<marks>[…・‥。、！？!?〜～ー\-—―\s]*)")
_ENDED = re.compile(r"[！？!?。]")
_WORD = re.compile(r"[一-龯々]{2,}")
_VOICED = str.maketrans("かきくけこさしすせそたちつてとはひふへほ", "がぎぐげござじずぜぞだぢづでどばびぶべぼ")
# Small kana are easily read as large ones.
_LARGE = str.maketrans("ゃゅょっ", "やゆよつ")
_HALF_VOICED = str.maketrans("はひふへほ", "ぱぴぷぺぽ")


@dataclass(frozen=True)
class SplitWord:
    first: TranslationItem
    second: TranslationItem
    # Marks after the first half, and the share of the word that it holds.
    pause: str
    share: float

    def divide(self, text: str) -> tuple[str, str]:
        letters = [index for index, letter in enumerate(text) if letter.isalnum()]
        if len(letters) < 2:
            return text, text
        count = min(len(letters) - 1, max(1, round(len(letters) * self.share)))
        cut = letters[count]
        return text[:cut].rstrip() + (self.pause or "…"), text[cut:]


@lru_cache(maxsize=1)
def _readings() -> dict[str, tuple[str, ...]]:
    try:
        lines = (default_model_dir() / READINGS_FILENAME).read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    return {line[0]: tuple(line[2:].split()) for line in lines if line and not line.startswith("#")}


def _sounds(kanji: str, first: bool, last: bool) -> set[str]:
    """A kanji's readings as they sound inside a word: 学 + 校 is がっこう."""
    sounds = set(_readings().get(kanji, ()))
    if not first:
        sounds |= {reading[0].translate(table) + reading[1:] for reading in sounds for table in (_VOICED, _HALF_VOICED)}
    if not last:
        sounds |= {reading[:-1] + "っ" for reading in sounds if len(reading) > 1 and reading[-1] in "つちくき"}
    return sounds


def _ends(word: str, kana: str) -> list[int] | None:
    """Where the reading of every kanji ends when ``word`` is read ``kana``."""
    word, kana = re.sub("(.)々", r"\1\1", word), kana.translate(_LARGE)

    def read(index: int, start: int) -> list[int] | None:
        if index == len(word):
            return [] if start == len(kana) else None
        for sound in sorted(_sounds(word[index], index == 0, index == len(word) - 1), key=len, reverse=True):
            if kana.startswith(sound.translate(_LARGE), start):
                rest = read(index + 1, start + len(sound))
                if rest is not None:
                    return [start + len(sound), *rest]
        return None

    return read(0, 0)


def _spoken_before(texts: Sequence[str], kana: str) -> tuple[int, str, list[int]] | None:
    """The latest kanji word read ``kana``, the text it is in, and its kanji's ends."""
    for number in range(len(texts) - 1, -1, -1):
        for run in reversed(_WORD.findall(texts[number])):
            for size in range(min(len(run), 4), 1, -1):
                for start in range(len(run) - size + 1):
                    ends = _ends(run[start:start + size], kana)
                    if ends:
                        return number, run[start:start + size], ends
    return None


def join_split_words(items: Sequence[TranslationItem], target: str) -> tuple[list[TranslationItem], dict[str, SplitWord]]:
    """The items to translate, and by id those that stand for two balloons."""
    joined: list[TranslationItem] = []
    words: dict[str, SplitWord] = {}
    skip = False
    for index, item in enumerate(items):
        if skip:
            skip = False
            continue
        joined.append(item)
        if target != "ko" or index + 1 == len(items):
            continue
        halves = _HALF.fullmatch(item.text), _HALF.fullmatch(items[index + 1].text)
        if not all(halves) or _ENDED.search(halves[0]["marks"]):
            continue
        first, second = (hiragana(half["kana"]) for half in halves)
        earlier = items[max(0, index - BALLOONS_BEFORE):index]
        found = _spoken_before([other.text for other in earlier], first + second)
        if found is None:
            continue
        number, word, ends = found
        # The names beside the word belong to it here as well.
        names = {name: value for name, value in earlier[number].glossary.items() if name in word}
        joined[-1] = item.model_copy(update={
            "text": word + halves[1]["marks"].strip(), "glossary": names,
            "glossary_scope": earlier[number].glossary_scope if names else "",
            "unconfirmed_names": [name for name in earlier[number].unconfirmed_names if name in names],
        })
        share = (ends.index(len(first)) + 1) / len(ends) if len(first) in ends else len(first) / len(first + second)
        words[item.id] = SplitWord(item, items[index + 1], halves[0]["marks"].strip(), share)
        skip = True
    return joined, words


def divide_results(results: Sequence[TranslationResult], words: dict[str, SplitWord]) -> list[TranslationResult]:
    divided = []
    for result in results:
        word = words.get(result.id)
        if word is None:
            divided.append(result)
            continue
        texts = word.divide(result.translated_text) if result.success else ("", "")
        divided += [result.model_copy(update={"id": item.id, "source_text": item.text, "translated_text": text})
                    for item, text in zip((word.first, word.second), texts)]
    return divided
