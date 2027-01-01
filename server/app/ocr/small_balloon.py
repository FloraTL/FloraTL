"""Find the small balloon a sound or a short word is drawn in.

Its bold letters fill it, often touch its outline or are hollow themselves, so
it does not look like the paper of a dialogue. It has a dark line all around
instead, which the white glow of lettering on artwork has not.
"""
from __future__ import annotations

import math
import re

import cv2
import numpy as np

from app.models.schemas import OCRRegion
from app.ocr.overlay_background import OverlayBackgroundClassifier

_KANA_WORD = re.compile(r"[ぁ-んァ-ヶー]{1,6}")
_NOT_LETTERS = re.compile(r"[^\wー]|_")
# Text that has not been read yet.
UNREAD = "?"
WHITE = 215
LINE = 150
# The balloon ends within this many sizes of the text, and is at most this many times its area.
AROUND, LARGEST = 1.0, 7
# How much of the box of the text lies in it, which may be larger than the balloon.
COVERED = 0.45
# Letters that touch the outline cut notches this deep into the paper, in shares of its shorter side.
NOTCH, NOTCHED = 0.15, 0.85
# How much of its shape is convex without its tail, which is narrower than this share.
ROUND, TAIL = 0.9, 0.12
# How much of its edge is a line, which is at most this wide.
ENCLOSED, WIDEST_LINE = 0.9, 4
# Glow follows the letters; a balloon leaves this share of its paper around them.
PAPER = 0.3

Found = tuple[np.ndarray, int, int]


def _may_have_one(region: OCRRegion) -> bool:
    return region.source_text == UNREAD or _KANA_WORD.fullmatch(_NOT_LETTERS.sub("", region.source_text)) is not None


def small_balloon(region: OCRRegion, classifier: OverlayBackgroundClassifier) -> Found | None:
    """The paper in the outline around a short word and where it starts, or None."""
    box = region.box
    if classifier.cut_tails or not _may_have_one(region):
        return None
    key = ("small", box.x, box.y, box.width, box.height)
    if key not in classifier.papers:
        found = _find(region, classifier.pixels)
        if found is not None:
            found[0].flags.writeable = False
        classifier.papers[key] = found
    return classifier.papers[key]


def _find(region: OCRRegion, pixels: np.ndarray) -> Found | None:
    box, reach = region.box, AROUND * max(region.box.width, region.box.height) + 8
    left, top = max(0, int(box.x - reach)), max(0, int(box.y - reach))
    right, bottom = min(pixels.shape[1], math.ceil(box.x + box.width + reach)), min(pixels.shape[0], math.ceil(box.y + box.height + reach))
    x0, y0 = max(0, int(box.x) - left), max(0, int(box.y) - top)
    x1, y1 = math.ceil(box.x + box.width) - left, math.ceil(box.y + box.height) - top
    if x1 - x0 < 6 or y1 - y0 < 6 or right - left < 9 or bottom - top < 9:
        return None
    view = pixels[top:bottom, left:right]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(view >= WHITE), connectivity=4)
    area = (x1 - x0) * (y1 - y0)
    best: tuple[int, Found] | None = None
    for label in np.unique(labels[y0:y1, x0:x1]):
        x, y, width, height, _ = map(int, stats[label])
        if (not label or width < 0.6 * (x1 - x0) or height < 0.6 * (y1 - y0) or width * height > 2 * LARGEST * area
                or x == 0 or y == 0 or x + width == view.shape[1] or y + height == view.shape[0]):
            continue
        component = np.uint8(labels[y:y + height, x:x + width] == label)
        whole = _balloon(component, x, y, view, (x0, y0, x1, y1))
        size = 0 if whole is None else int(np.count_nonzero(whole))
        if size and size <= LARGEST * area and (best is None or size < best[0]):
            # Closed along its edge, so that a letter in a notch is a hole like the others.
            edge = whole - cv2.erode(whole, np.ones((3, 3), np.uint8), borderValue=0)
            best = size, (component | edge, left + x, top + y)
    return best[1] if best else None


def _filled(component: np.ndarray) -> np.ndarray:
    whole = np.zeros_like(component)
    outline, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(whole, outline, -1, 1, cv2.FILLED)
    return whole


def _ellipse(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def _balloon(component: np.ndarray, x: int, y: int, view: np.ndarray, text: tuple[int, int, int, int]) -> np.ndarray | None:
    """The balloon with everything drawn in it, or None."""
    height, width = component.shape
    side = min(width, height)
    edge = max(WIDEST_LINE + 2, math.ceil(NOTCH * side) + 1)
    whole = _filled(np.pad(component, edge))
    area = (text[2] - text[0]) * (text[3] - text[1])
    x0, y0, x1, y1 = (max(0, text[0] - x + edge), max(0, text[1] - y + edge), max(0, text[2] - x + edge), max(0, text[3] - y + edge))
    if np.count_nonzero(whole[y0:y1, x0:x1]) < NOTCHED * area:
        whole = _filled(cv2.morphologyEx(whole, cv2.MORPH_CLOSE, _ellipse(math.ceil(NOTCH * side))))
    size = np.count_nonzero(whole)
    if (np.count_nonzero(whole[y0:y1, x0:x1]) < COVERED * area or not whole[min(whole.shape[0] - 1, (y0 + y1) // 2), min(whole.shape[1] - 1, (x0 + x1) // 2)]
            or np.count_nonzero(component) < PAPER * size):
        return None
    body = cv2.morphologyEx(whole, cv2.MORPH_OPEN, _ellipse(max(1, round(TAIL * side))))
    if not body.any() or np.count_nonzero(body) < ROUND * cv2.contourArea(cv2.convexHull(cv2.findNonZero(body))):
        return None
    # The line around it.
    around = cv2.copyMakeBorder(view, edge, edge, edge, edge, cv2.BORDER_CONSTANT, value=255)[y:y + height + 2 * edge, x:x + width + 2 * edge]
    ring = (cv2.dilate(whole, np.ones((3, 3), np.uint8)) - whole) > 0
    reach = 2 * WIDEST_LINE + 1
    dark = cv2.dilate(np.uint8((around < LINE) & (whole == 0)), np.ones((reach, reach), np.uint8))
    if np.count_nonzero(dark[ring]) < ENCLOSED * np.count_nonzero(ring):
        return None
    return whole[edge:edge + height, edge:edge + width]
