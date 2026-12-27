"""Read lettering that every text detector missed inside a known balloon.

Nothing but lettering is printed on the paper of a balloon. What the known
texts there do not cover is read directly instead of being detected again.
"""
from __future__ import annotations

import logging
import re

import cv2
import numpy as np

from app.models.schemas import Box, OCRRegion
from app.ocr.letter_size import units
from app.ocr.overlay_background import OverlayBackgroundClassifier
from app.ocr.speech_reader import MINIMUM_CONFIDENCE, PageReading
from app.ocr.text_layout import balloon_area, filled, letter_size

logger = logging.getLogger(__name__)

INK = 150
# All in letters: the blur around known text, the largest piece of a letter,
# and how far apart the pieces of one line are, across and along it.
BLUR = 0.15
LARGEST_PIECE = 2.2
ACROSS, ALONG = 0.45, 0.7
# Less than this is dust, a dot or the end of a stroke.
SMALLEST = (0.45, 0.6)
SMALLEST_INK = 0.1
PADDING = 0.12
# The outline of a balloon and its soft edge.
OUTLINE = 2
# How much of a line may be text that is known already.
KNOWN = 0.3
# A lone character is easily imagined.
LONE_CONFIDENCE = 0.9
_JAPANESE = re.compile(r"[ぁ-んァ-ヶ一-龯々]")

Bounds = tuple[int, int, int, int]


def _padding(letter: float) -> int:
    return max(2, int(PADDING * letter))


def _cover(regions: list[OCRRegion], shape: tuple[int, int]) -> np.ndarray:
    covered = np.zeros(shape, dtype=np.uint8)

    def add(left: float, top: float, right: float, bottom: float) -> None:
        covered[max(0, int(top)):max(0, int(bottom) + 1), max(0, int(left)):max(0, int(right) + 1)] = 1

    for region in regions:
        box, blur = region.box, letter_size(region) * BLUR
        add(box.x - blur, box.y - blur, box.x + box.width + blur, box.y + box.height + blur)
        for polygon in region.annotation_polygons:
            xs, ys = [point[0] for point in polygon], [point[1] for point in polygon]
            add(min(xs) - 2, min(ys) - 2, max(xs) + 2, max(ys) + 2)
    return covered


def _is_inside(box: Box, bounds: Bounds) -> bool:
    width = min(box.x + box.width, bounds[2]) - max(box.x, bounds[0])
    height = min(box.y + box.height, bounds[3]) - max(box.y, bounds[1])
    return width > 0 and height > 0 and width * height > box.width * box.height / 2


def find_leftovers(regions: list[OCRRegion], classifier: OverlayBackgroundClassifier) -> list[tuple[Bounds, float]]:
    """Where uncovered lettering is, with the size of the letters beside it."""
    from app.ocr.text_replacement import _region_background

    classifier.texts = regions
    balloons: dict[tuple[int, ...], tuple[np.ndarray, list[float]]] = {}
    for region in regions:
        found = balloon_area(region, _region_background(region, classifier).component_id, classifier)
        if found is not None:
            component, left, top = found
            balloons.setdefault((left, top, *component.shape), (component, []))[1].append(letter_size(region))
    if not balloons:
        return []
    covered = _cover(regions, classifier.pixels.shape)
    found_bounds: dict[Bounds, float] = {}
    for (left, top, height, width), (component, sizes) in balloons.items():
        letter = float(np.median(sizes))
        size = 2 * OUTLINE + 1
        inside = cv2.erode(filled(component), np.ones((size, size), np.uint8))[1:-1, 1:-1]
        view = (slice(top, top + height), slice(left, left + width))
        ink = np.uint8((classifier.pixels[view] < INK) & (inside > 0) & (covered[view] == 0))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        letters = (stats[:, 4] >= 3) & (stats[:, 2:4].max(axis=1) <= LARGEST_PIECE * letter)
        letters[0] = False
        ink = np.uint8(letters[labels])
        if not ink.any():
            continue
        reach = np.ones((max(3, int(letter * ALONG)), max(3, int(letter * ACROSS))), np.uint8)
        count, lines = cv2.connectedComponents(cv2.dilate(ink, reach))
        for line in range(1, count):
            ys, xs = np.nonzero((lines == line) & (ink > 0))
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            if x1 - x0 < SMALLEST[0] * letter or y1 - y0 < SMALLEST[1] * letter or len(xs) < SMALLEST_INK * letter ** 2:
                continue
            # Pieces all around known text are not a line of their own.
            if (covered[top + y0:top + y1, left + x0:left + x1].mean() > KNOWN
                    or any(_is_inside(region.box, (left + x0, top + y0, left + x1, top + y1)) for region in regions)):
                continue
            pad = _padding(letter)
            found_bounds[(max(0, left + x0 - pad), max(0, top + y0 - pad),
                          min(classifier.pixels.shape[1], left + x1 + pad),
                          min(classifier.pixels.shape[0], top + y1 + pad))] = letter
    return list(found_bounds.items())


def read_leftovers(
    regions: list[OCRRegion], classifier: OverlayBackgroundClassifier, reading: PageReading,
) -> list[OCRRegion]:
    """The texts among the leftovers, to be merged with the known ones."""
    from app.ocr.detector import script_candidate

    result = []
    for number, ((left, top, right, bottom), letter) in enumerate(find_leftovers(regions, classifier), 1):
        text, confidence = reading.read_crop((left, top, right, bottom))
        letters = len(_JAPANESE.findall(text))
        if not letters or confidence < (LONE_CONFIDENCE if letters == 1 else MINIMUM_CONFIDENCE):
            continue
        width, height = right - left, bottom - top
        horizontal = width > height * 1.35
        outline = [[left, top], [right, top], [right, bottom], [left, bottom]]
        result.append(OCRRegion(
            id=f"leftover-{number}", source_text=text, confidence=confidence,
            box=Box(x=left, y=top, width=width, height=height), polygon=outline, source_polygons=[outline],
            script_candidate=script_candidate(text), orientation="horizontal" if horizontal else "vertical",
            source_font_size=min(letter, width, height),
            letter_size=((width if horizontal else height) - 2 * _padding(letter)) / units(text),
        ))
    if result:
        logger.info("Read %d texts left inside balloons", len(result))
    return result
