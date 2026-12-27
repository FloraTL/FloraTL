"""Find the balloon or box around a text by its outline, whatever shade its paper has.

Paper that is shaded from white to grey is no even area. Looking for one finds
only its white part, or the white glow of the letters, which is far too small.
"""
from __future__ import annotations

import cv2
import numpy as np

from app.models.schemas import OCRRegion
from app.ocr.detector import source_polygons
from app.ocr.text_layout import ARTWORK, letter_size

# Looked at with letters of this many pixels. Screentone is even grey then.
LETTER = 14
# All in letters of that size: how far the outline may be away, how wide a line
# may be, and what is too narrow to be a part of the box.
REACH, LINE, NARROW = 14, 0.35, 1.4
# A line is darker than what is beside it by this much, or simply black.
DARKER, BLACK = 25, 90
# Smaller marks are the dots of screentone. Longer ones are no letters, even
# where the box of a text reaches over them.
DOT, OUTLINE = 0.5, 4.0
# A balloon fills its hull. Joined boxes have steps, but straight sides.
ROUND = 0.93
MOST_CORNERS, STRAIGHT = 10, 0.85
# The share of the text inside, and the largest box in sizes of the text.
INSIDE, LARGEST = 0.9, 14
# An outline is a sharp step almost all around, unlike shading that turns dark.
STEP, SHARP = 90, 0.75


# How far the white glow of the letters reaches into the paper, in letters.
GLOW = 0.45
# Paper is shaded when this much of it, away from the letters, has a light grey
# tone. On 40 pages without such paper no balloon reached 0.05.
GREY, SHADED_SHARE = (150, 240), 0.35
# So much of the box has to be left to tell.
ENOUGH_PAPER = 0.02


def is_shaded(found: tuple[np.ndarray, int, int], region: OCRRegion, pixels: np.ndarray) -> bool:
    """Whether the paper in this outline is grey, so that white must not replace its letters."""
    inside, left, top = found
    height, width = inside.shape
    view = pixels[top:top + height, left:left + width]
    paper = cv2.erode(np.pad(inside, 1), np.ones((9, 9), np.uint8))[1:-1, 1:-1]
    ink = cv2.dilate(np.uint8(view < BLACK), _ellipse(letter_size(region) * GLOW * 2))
    tones = cv2.blur(view, (5, 5))[(paper > 0) & (ink == 0)]
    return len(tones) > ENOUGH_PAPER * np.count_nonzero(inside) and float(np.mean((tones >= GREY[0]) & (tones <= GREY[1]))) >= SHADED_SHARE


def _ellipse(size: float) -> np.ndarray:
    side = 2 * max(1, round(size / 2)) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))


def _has_straight_sides(outline: np.ndarray) -> bool:
    corners = cv2.approxPolyDP(outline, LETTER * 0.5, True)[:, 0].astype(float)
    sides = np.abs(np.roll(corners, -1, axis=0) - corners)
    lengths = np.hypot(*sides.T)
    level = sides.min(axis=1) <= 0.2 * lengths
    return len(corners) <= MOST_CORNERS and lengths[level].sum() >= STRAIGHT * lengths.sum()


def outlined_box(region: OCRRegion, regions: list[OCRRegion], pixels: np.ndarray) -> tuple[np.ndarray, int, int] | None:
    """The inside of a closed outline around the text and where it starts, or None.

    ``pixels`` is the grey page. Whatever is drawn inside, apart from the texts,
    makes it a panel, which is no place for a translation.
    """
    letter, box = letter_size(region), region.box
    if letter <= 0:
        return None
    page_height, page_width = pixels.shape
    reach = letter * REACH
    left, top = max(0, int(box.x - reach)), max(0, int(box.y - reach))
    right, bottom = min(page_width, int(box.x + box.width + reach) + 1), min(page_height, int(box.y + box.height + reach) + 1)
    if right - left < 3 or bottom - top < 3:
        return None
    scale = min(1.0, LETTER / letter)
    size = max(3, round((right - left) * scale)), max(3, round((bottom - top) * scale))
    view = cv2.resize(pixels[top:bottom, left:right], size, interpolation=cv2.INTER_AREA)
    letter *= scale

    def drawn(items: list[OCRRegion], *, whole: bool = False) -> np.ndarray:
        result = np.zeros(view.shape, dtype=np.uint8)
        for item in items:
            area = item.box
            around = [[(area.x, area.y), (area.x + area.width, area.y), (area.x + area.width, area.y + area.height), (area.x, area.y + area.height)]]
            for polygon in around if whole else [*(source_polygons(item) or around), *item.annotation_polygons]:
                points = (np.asarray(polygon, dtype=np.float64) - (left, top)) * scale
                if points.ndim == 2 and len(points) >= 3 and np.isfinite(points).all():
                    cv2.fillPoly(result, [np.rint(points).astype(np.int32)], 1)
        return result

    texts = cv2.dilate(drawn(regions), _ellipse(letter * 0.3))
    beside = cv2.morphologyEx(view, cv2.MORPH_CLOSE, _ellipse(letter * LINE * 2))
    marks = np.uint8((beside.astype(np.int16) - view > DARKER) | (view < BLACK))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(marks, connectivity=8)
    length = stats[:, 2:4].max(axis=1)[labels]
    lines = np.uint8((marks > 0) & (length > DOT * letter) & ((texts == 0) | (length > OUTLINE * letter)))
    # Outlines have small gaps, above all after the picture was made smaller.
    free = cv2.erode(1 - lines, np.ones((3, 3), np.uint8))
    own = drawn([region], whole=True)

    def around_text(area: np.ndarray) -> np.ndarray | None:
        count, labels = cv2.connectedComponents(area, connectivity=4)
        overlaps = np.bincount(labels[own > 0], minlength=count)
        overlaps[0] = 0
        return np.uint8(labels == overlaps.argmax()) if overlaps.any() else None

    inside = around_text(free)
    if inside is None:
        return None
    contours, _ = cv2.findContours(inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(inside, contours, -1, 1, cv2.FILLED)
    # What leaks out through a gap is narrow at that place.
    inside = around_text(cv2.morphologyEx(inside, cv2.MORPH_OPEN, _ellipse(letter * NARROW)))
    if inside is None:
        return None
    rows, columns = np.flatnonzero(inside.any(axis=1)), np.flatnonzero(inside.any(axis=0))
    if ((rows[0] == 0 and top > 0) or (columns[0] == 0 and left > 0)
            or (rows[-1] == view.shape[0] - 1 and bottom < page_height) or (columns[-1] == view.shape[1] - 1 and right < page_width)):
        return None
    area = np.count_nonzero(inside)
    if inside[own > 0].mean() < INSIDE or area > LARGEST * np.count_nonzero(own):
        return None
    contours, _ = cv2.findContours(inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=cv2.contourArea)
    if area < ROUND * cv2.contourArea(cv2.convexHull(outline)) and not _has_straight_sides(outline):
        return None
    around = np.ones((2 * max(1, round(letter * 0.25)) + 1,) * 2, np.uint8)
    step = cv2.dilate(view, around).astype(np.int16) - cv2.erode(view, around)
    if np.mean(step[outline[:, 0, 1], outline[:, 0, 0]] > STEP) < SHARP:
        return None
    count, _, stats, _ = cv2.connectedComponentsWithStats(lines & cv2.erode(inside, _ellipse(letter * 0.4)), connectivity=8)
    if count > 1 and stats[1:, 2:4].min(axis=1).max() > ARTWORK * letter:
        return None
    whole = cv2.resize(cv2.dilate(inside, np.ones((3, 3), np.uint8)), (right - left, bottom - top), interpolation=cv2.INTER_NEAREST)
    x, y, width, height = cv2.boundingRect(whole)
    return whole[y:y + height, x:x + width], left + x, top + y
