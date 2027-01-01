"""Read the ruby beside words that are not usual, so that the translation knows how they are said.

A model knows 友達 without its ruby, and being told made no difference or a worse sentence. What it
guesses at are names and coined words: 大和, 僕っ子. Only those are read, which are few on a page.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from functools import lru_cache
from itertools import groupby
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from app.core.names import KANJI, find_names, normalize
from app.models.schemas import OCRRegion, ReadingHint
from app.ocr.name_readings import plausible

if TYPE_CHECKING:
    from app.ocr.speech_reader import Glyph, PageReading

logger = logging.getLogger(__name__)
USUAL_WORDS_FILENAME = "usual_words.txt"
# Kanji, also with a small kana between them: 僕っ子.
WORD = re.compile(f"[{KANJI}]+(?:[っッ][{KANJI}]+)*")
# Kanji that are put before or after any word.
_AFFIXES = frozenset("俺僕私君彼今前後中内達様家人者日月年全毎大小新同各一二三四五六七八九十数何本当的性目方時間物所手気第初最再不未無非超")
_PARTICLES = "はがをにでとのもへやかだなよね"
_PRONOUN = re.compile(f"[私俺僕](?=[{KANJI}])")
_CALLED = re.compile("さん|くん|ちゃん|さま|どの|せんぱい")
_KANA = re.compile("[ぁ-んァ-ヶー]")
_SMALL = {"よ": "ょ", "ゆ": "ゅ", "や": "ゃ", "つ": "っ", "ヨ": "ョ", "ユ": "ュ", "ヤ": "ャ", "ツ": "ッ"}
# Ruby begins right beside the character and is about half as wide.
_BESIDE, _WIDE, _ABOVE = 0.02, 0.62, 0.35
_RUBY_SIZE = 0.5
_INK = 60
_ENLARGED = 4
_TOGETHER = 6
_SURE = 0.6


def is_made_of(word: str, usual: set[str] | frozenset[str]) -> bool:
    """Whether the word is one of ``usual``, or several of them one after another."""
    reached = [True] + [False] * len(word)
    for end in range(1, len(word) + 1):
        reached[end] = any(reached[start] and (
            word[start:end] in usual if end - start > 1 or len(word) == 1 else word[start:end] in _AFFIXES) for start in range(end))
    return reached[-1]


@lru_cache(maxsize=1)
def _usual() -> frozenset[str]:
    from app.ocr.speech_reader import default_model_dir

    try:
        lines = (default_model_dir() / USUAL_WORDS_FILENAME).read_text(encoding="utf-8").splitlines()
    except OSError:
        return frozenset()
    return frozenset(line for line in lines if line and not line.startswith("#"))


def unusual_words(text: str) -> list[tuple[int, int]]:
    """Where the words stand that a translation may not know: names and coined words."""
    usual = _usual()
    if not usual:
        return []
    found = []
    for match in WORD.finditer(text):
        word, begin, after = match[0], match.start(), text[match.end():]
        if is_made_of(word, usual):
            continue
        if _PRONOUN.match(word):
            word, begin = word[1:], begin + 1
        if len(word) > 2 and "ぁ" <= after[:1] <= "ん" and after[0] not in _PARTICLES and not _CALLED.match(after):
            # The verb after a name: 真人 of 真人聞いてる.
            start = next((start for start in range(2, len(word)) if word[start:] in usual), len(word))
            word = word[:start]
        if not is_made_of(word, usual):
            found.append((begin, begin + len(word)))
    return found


def _as_printed(word: str, kana: str) -> str:
    """Small kana are hard to tell from large ones in ruby. The kanji often say which it is."""
    from app.translators.split_words import _ends

    kanji = re.sub("[っッ]", "", word)
    places = [place for place, character in enumerate(kana) if place and character in _SMALL]
    if kanji != word or not places or len(places) > 4 or _spelled(kanji, kana, _ends):
        return kana
    fitting = []
    for choice in range(1, 2 ** len(places)):
        small = {place for bit, place in enumerate(places) if choice >> bit & 1}
        other = "".join(_SMALL[character] if place in small else character for place, character in enumerate(kana))
        if _spelled(kanji, other, _ends):
            fitting.append(other)
    return fitting[0] if len(fitting) == 1 else kana


def _spelled(kanji: str, kana: str, ends) -> bool:
    """Whether the kanji can be read like this, with the kana in their right size."""
    stops = ends(kanji, kana)
    if stops is None:
        return False
    from app.translators.split_words import _sounds

    return all(kana[start:end] in _sounds(character, place == 0, place == len(kanji) - 1)
               for place, (character, start, end) in enumerate(zip(re.sub("(.)々", r"\1\1", kanji), [0, *stops], stops)))


def _goes_on(word: str, kana: str, after: str) -> bool:
    """Whether the word ends in the kana after it: 詣で is read もうで."""
    from app.translators.split_words import _readings

    return bool(after) and any(
        kana.endswith(reading[:cut]) and reading[cut] == after for reading in _readings().get(word[-1], ()) for cut in range(1, len(reading)))


class _Spot:
    """Kanji of a word in one column, and the strip beside them where their ruby would be."""

    def __init__(self, corner: int, letters: list[Glyph], partly: bool, bounds: tuple[int, int, int, int], size: float) -> None:
        self.corner, self.letters, self.partly, self.bounds, self.size = corner, letters, partly, bounds, size
        self.ruby: list[tuple[float, float, str, float]] = []


def _strip(column: list[Glyph], start: int, end: int, before: list[Glyph], corner: tuple[int, int], page: np.ndarray) -> tuple[tuple[int, int, int, int], float] | None:
    boxes = [box for _, _, box in column[start:end]]
    size = float(np.median([max(box[2] - box[0], box[3] - box[1]) for box in boxes]))
    right, top, bottom = max(box[2] for box in boxes), boxes[0][1] - _ABOVE * size, boxes[-1][3] + _ABOVE * size
    # A kanji above or below has ruby of its own.
    if start and WORD.fullmatch(column[start - 1][0]):
        top = boxes[0][1]
    if end < len(column) and WORD.fullmatch(column[end][0]):
        bottom = boxes[-1][3]
    edge = min((box[0] for _, _, box in before if box[1] < bottom and box[3] > top), default=right + size)
    x1, x2 = round(corner[0] + right + _BESIDE * size), round(corner[0] + min(right + _WIDE * size, edge))
    y1, y2 = max(0, round(corner[1] + top)), min(page.shape[0], round(corner[1] + bottom))
    if size < 10 or x2 - x1 < .25 * size or x2 > page.shape[1] or y2 <= y1:
        return None
    strip = page[y1:y2, x1:x2].astype(int)
    rows = (abs(strip - int(np.median(strip))) > _INK).any(axis=1).nonzero()[0]
    # A single こ is hardly a quarter as high as its kanji.
    return ((x1, y1, x2, y2), size) if len(rows) and rows[-1] - rows[0] >= .15 * size else None


def _read(reading: PageReading, spots: list[_Spot]) -> None:
    """Read several strips side by side in one picture, which takes no longer than one."""
    tiles = [reading.image.crop(spot.bounds) for spot in spots]
    tiles = [tile.resize((tile.width * _ENLARGED, tile.height * _ENLARGED), Image.Resampling.LANCZOS) for tile in tiles]
    gap = max(8, round(_ENLARGED * max(spot.size for spot in spots) / 2))
    picture = Image.new("RGB", (sum(tile.width + gap for tile in tiles), max(tile.height for tile in tiles)), "white")
    places, x = [], 0
    for tile in tiles:
        picture.paste(tile, (x, 0))
        places.append((x, x + tile.width))
        x += tile.width + gap
    for character, sure, box in reading.reader.few_letters(picture, _ENLARGED * _RUBY_SIZE * min(spot.size for spot in spots)):
        middle = (box[0] + box[2]) / 2
        for spot, (left, right) in zip(spots, places):
            if left - gap / 3 <= middle <= right + gap / 3:
                spot.ruby.append((spot.bounds[1] + box[1] / _ENLARGED, spot.bounds[1] + box[3] / _ENLARGED, character, sure))


def _said(spot: _Spot) -> tuple[str, str, float] | None:
    """The part of the word that has ruby, its reading, and how sure it is."""
    ruby = [(top, bottom, character, sure) for top, bottom, character, sure in sorted(spot.ruby) if _KANA.fullmatch(character)]
    if not ruby or any(WORD.fullmatch(character) for _, _, character, _ in spot.ruby):
        return None
    sure = float(np.mean([item[3] for item in ruby]))
    first, last = min(item[0] for item in ruby), max(item[1] for item in ruby)
    letters = spot.letters
    if len(letters) > 2 and not spot.partly:
        # 平助 of 宮木平助 when 宮木 has none.
        beside = [place for place, (_, _, box) in enumerate(letters)
                  if min(last, spot.corner + box[3]) - max(first, spot.corner + box[1]) >= .3 * (box[3] - box[1])]
        if beside:
            letters = letters[beside[0]:beside[-1] + 1]
    return "".join(character for character, _, _ in letters), "".join(character for _, _, character, _ in ruby), sure


def read_printed_readings(reading: PageReading, regions: list[OCRRegion]) -> list[OCRRegion]:
    """Add how the unusual words are read to the texts in which their ruby is printed."""
    from app.ocr.speech_reader import _columns

    wanted: list[tuple[int, list[_Spot | str]]] = []
    page = np.asarray(reading.image.convert("L"))
    for index, region in enumerate(regions):
        names = [normalize(name) for name, _, _ in find_names(region.source_text)]
        if region.orientation != "vertical" or not (names or unusual_words(region.source_text)):
            continue
        found = reading.letters(region, regions)
        if found is None:
            continue
        columns, corner = _columns(found[0]), found[1]
        places = [(number, place) for number, column in enumerate(columns) for place in range(len(column))]
        text = normalize("".join(columns[number][place][0] if len(columns[number][place][0]) == 1 else "・" for number, place in places))
        words = {*unusual_words(text), *((start, end) for name, start, end in find_names(text) if WORD.fullmatch(name))}
        for start, end in sorted(words):
            if text[start:end] in region.source_text:
                # The small kana inside a word has no ruby, but is said as well.
                pieces = [[*group] for _, group in groupby(range(start, end), key=lambda at: (places[at][0], text[at] in "っッ"))]
                parts: list[_Spot | str] = []
                for piece in pieces:
                    if text[piece[0]] in "っッ":
                        parts.append(text[piece[0]:piece[-1] + 1])
                        continue
                    number, first = places[piece[0]]
                    column = columns[number]
                    strip = _strip(column, first, first + len(piece), columns[number - 1] if number else [], corner, page)
                    if strip is None:
                        break
                    parts.append(_Spot(corner[1], [(text[at], *column[places[at][1]][1:]) for at in piece], len(pieces) > 1, *strip))
                else:
                    wanted.append((index, parts))
    spots = [part for _, parts in wanted for part in parts if isinstance(part, _Spot)]
    if not spots:
        return regions
    for start in range(0, len(spots), _TOGETHER):
        _read(reading, spots[start:start + _TOGETHER])
    result = list(regions)
    for index, parts in wanted:
        said = [(part, part, 1.0) if isinstance(part, str) else _said(part) for part in parts]
        if None in said:
            continue
        written, kana = "".join(part[0] for part in said), "".join(part[1] for part in said)
        sure = min(part[2] for part in said)
        kana = _as_printed(written, kana)
        if sure < _SURE or not plausible(re.sub("[っッ]", "", written), kana) or written not in result[index].source_text:
            continue
        region = result[index]
        end = region.source_text.index(written) + len(written)
        if _goes_on(written, kana, region.source_text[end:end + 1]):
            continue
        changes: dict[str, object] = {"printed_readings": {**region.printed_readings, written: kana}}
        if any(written == name for name, _, _ in find_names(region.source_text)):
            # Also remembered for the pages of the work that print it without ruby.
            x1, y1, x2, y2 = parts[0].bounds
            hint = ReadingHint(base_text=written, reading=kana, confidence=sure, polygon=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]], source="dialogue_reader")
            changes["reading_hints"] = [*(old for old in region.reading_hints if old.base_text != written), hint]
        result[index] = region.model_copy(update=changes)
    return result


def readings_for(texts: Sequence[str], regions: Sequence[OCRRegion]) -> list[dict[str, str]]:
    """What each text of a page should be told. Ruby is printed once, where a word comes first."""
    known: dict[str, str] = {}
    for region in regions:
        for word, kana in region.printed_readings.items():
            known.setdefault(word, kana)
    return [{word: kana for word, kana in known.items() if word in text} for text in texts]
