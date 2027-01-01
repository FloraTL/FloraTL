"""Read short words again that were found but could not be read.

The second detector sees ``ドキドキ`` in a small balloon or on the artwork, but
the reader of whole lines is rarely sure of such lettering, so it was thrown
away. The reader of the dialogue knows it well. Sound effects drawn on the
artwork are read only when the user wants them.
"""
from __future__ import annotations

import asyncio
import logging
import math
import re
from collections.abc import Awaitable, Callable

import cv2
import numpy as np
from PIL import Image

from app.models.schemas import Box, OCRRegion
from app.ocr.outlines import border_in_gap
from app.ocr.overlay_background import OverlayBackgroundClassifier
from app.ocr.small_balloon import UNREAD, small_balloon
from app.translators.sounds import is_listed

logger = logging.getLogger(__name__)

Bounds = tuple[float, float, float, float]
Points = list[list[float]]
Place = tuple[Bounds, Points]
Word = tuple[Bounds, list[Points]]

# On 47 pages 32 of 36 such readings were words, against 26 of 38 below it.
SURE = 0.9
# Small print on a pattern is misread with up to 0.91.
SURE_LINE = 0.93
# A line of dialogue is this many times as long as wide.
LINE = 2.5
FEWEST_LETTERS = 2
SMALLEST_SIDE = 12
MOST_PLACES = 32
# Letters of one word are this near, in sizes of the smaller one, and side by side or in a column.
NEAR, BESIDE = 0.5, 0.4
# and not much larger than each other.
LARGER = 2.2
_JAPANESE = re.compile(r"[ぁ-んァ-ヶ一-龯々]")
_KANJI = re.compile(r"[一-龯々]")
_LATIN = re.compile(r"[A-Za-z0-9]")
# Drops of sweat, steam and lines of surprise look like these.
_MARKS_OF_FEELING = re.compile(r"[つっツッくクシミ三ニ二ノへヘこコ]+")


def _is_one_word(a: Bounds, b: Bounds) -> bool:
    first, second = min(a[2] - a[0], a[3] - a[1]), min(b[2] - b[0], b[3] - b[1])
    small = min(first, second)
    across = max(a[0], b[0]) - min(a[2], b[2])
    down = max(a[1], b[1]) - min(a[3], b[3])
    return (max(first, second) < LARGER * small and max(across, down) < NEAR * small
            and min(across, down) < -BESIDE * small)


def _is_line(parts: list[Points]) -> bool:
    """Whether the letters are in one line, which may be slanted."""
    _, sides, _ = cv2.minAreaRect(np.float32([point for part in parts for point in part]))
    return max(sides) >= LINE * min(sides)


def joined(
    places: list[Place], balloons: list[tuple[int, ...] | None], pixels: np.ndarray | None = None,
) -> list[tuple[Word, tuple[int, ...] | None]]:
    """The places with those of one word put together, but never of two balloons or two panels."""
    words = [((bounds, [points]), balloon) for (bounds, points), balloon in zip(places, balloons)]
    index = 0
    while index < len(words):
        (bounds, parts), balloon = words[index]
        other = next((place for place in range(index + 1, len(words))
                      if words[place][1] == balloon and _is_one_word(bounds, words[place][0][0])
                      and not (pixels is not None and border_in_gap(bounds, words[place][0][0], pixels))), None)
        if other is None:
            index += 1
            continue
        (more, others), _ = words.pop(other)
        words[index] = ((min(bounds[0], more[0]), min(bounds[1], more[1]), max(bounds[2], more[2]), max(bounds[3], more[3])),
                        [*parts, *others]), balloon
        index = 0
    return words


def _holding(parts: list[Points]) -> Bounds:
    xs, ys = [point[0] for part in parts for point in part], [point[1] for part in parts for point in part]
    return min(xs), min(ys), max(xs), max(ys)


def _rounded(bounds: Bounds) -> tuple[int, int, int, int]:
    return int(bounds[0]), int(bounds[1]), math.ceil(bounds[2]), math.ceil(bounds[3])


async def _apart(
    words: list[Word], readings: list[tuple[str, float]],
    read: Callable[[list[tuple[int, int, int, int]]], Awaitable[list[tuple[str, float]]]],
) -> dict[int, list[tuple[Word, tuple[str, float]]]]:
    """The joined places that are several sounds in truth: ``スッ``, ``ガタッ`` drawn near each other.

    Nearness cannot tell them from the letters of one sound (``スタスタスタ``), but
    the table of sounds can: it knows the pieces and not the whole.
    """
    unknown = [index for index, ((_, parts), (text, _)) in enumerate(zip(words, readings))
               if len(parts) > 1 and not is_listed(text)]
    pieces = [(index, part) for index in unknown for part in words[index][1]]
    if not pieces:
        return {}
    alone = await read([_rounded(_holding([part])) for _, part in pieces])
    several: dict[int, list[tuple[Word, tuple[str, float]]]] = {}
    rest: dict[int, list[Points]] = {}
    for (index, part), reading in zip(pieces, alone):
        if is_word(*reading) and is_listed(reading[0]):
            several.setdefault(index, []).append(((_holding([part]), [part]), reading))
        else:
            rest.setdefault(index, []).append(part)
    # What is left may be one more sound in pieces, and has to be a word as well.
    left = [(index, (_holding(parts), parts)) for index, parts in rest.items() if index in several]
    for index in [index for index, _ in left if _KANJI.search(readings[index][0])]:
        # A sentence may begin like a sound.
        del several[index]
    left = [(index, word) for index, word in left if index in several]
    for (index, word), reading in zip(left, await read([_rounded(word[0]) for _, word in left]) if left else []):
        if is_word(*reading):
            several[index].append((word, reading))
        else:
            del several[index]
    return {index: found for index, found in several.items() if len(found) > 1}


def is_word(text: str, confidence: float) -> bool:
    letters = "".join(_JAPANESE.findall(text))
    return (confidence >= SURE and len(letters) >= FEWEST_LETTERS and not _LATIN.search(text)
            and not _MARKS_OF_FEELING.fullmatch(letters))


def _region(name: str, bounds: Bounds, parts: list[Points], text: str, confidence: float) -> OCRRegion:
    from app.ocr.detector import script_candidate

    left, top, right, bottom = bounds
    width, height = right - left, bottom - top
    return OCRRegion(
        id=name, source_text=text or UNREAD, confidence=confidence, box=Box(x=left, y=top, width=width, height=height),
        polygon=[[left, top], [right, top], [right, bottom], [left, bottom]], source_polygons=parts,
        script_candidate=script_candidate(text), orientation="vertical" if height >= width else "horizontal",
        source_font_size=min(min(max(p[0] for p in part) - min(p[0] for p in part), max(p[1] for p in part) - min(p[1] for p in part))
                             for part in parts), surely_read=bool(text))


async def read_short_words(
    places: list[Place], image: Image.Image, regions: list[OCRRegion],
    read: Callable[[list[tuple[int, int, int, int]]], Awaitable[list[tuple[str, float]]]], *, sounds: bool,
) -> list[OCRRegion]:
    """The words among the places that nothing was read in."""
    from app.ocr.background_text import is_sound
    from app.ocr.missing_text import _is_reading_of

    places = [place for place in places if min(place[0][2] - place[0][0], place[0][3] - place[0][1]) >= SMALLEST_SIDE][:MOST_PLACES]
    if not places:
        return []
    unread = [_region(f"place-{index}", bounds, [points], "", 0.0) for index, (bounds, points) in enumerate(places)]

    def find_balloons() -> list[tuple[int, ...] | None]:
        classifier = OverlayBackgroundClassifier(image)
        found = [small_balloon(region, classifier) for region in unread]
        return [None if balloon is None else (balloon[1], balloon[2], *balloon[0].shape) for balloon in found]

    balloons = await asyncio.to_thread(find_balloons)
    known = joined(places, balloons, np.asarray(image.convert("L")))
    if not sounds:
        # A line of handwriting on the artwork is dialogue; only its reading tells it from a sound.
        known = [(word, balloon) for word, balloon in known if balloon is not None or _is_line(word[1])]
    words = [word for word, _ in known]
    readings = await read([_rounded(bounds) for bounds, _ in words]) if words else []
    several = await _apart(words, readings, read)
    spoken = [(word, balloon, reading) for index, ((word, balloon), reading) in enumerate(zip(known, readings))
              for word, reading in several.get(index, [(word, reading)])]
    found = []
    for index, ((bounds, parts), balloon, (text, confidence)) in enumerate(spoken, 1):
        if not is_word(text, confidence):
            continue
        if balloon is None and (not sounds if is_sound(text) else confidence < SURE_LINE):
            continue
        region = _region(f"word-{index}", bounds, parts, text, confidence)
        if not _is_reading_of(region, regions):
            found.append(region)
    if found:
        logger.info("Read %d of %d short words again", len(found), len(words))
    return found
