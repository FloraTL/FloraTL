"""Which texts an outline stands between.

The paper of a balloon ends at its line. Lettering on the other side has other
paper around it, or artwork, however near it stands. That also holds where a
large letter drawn beside a balloon reaches over its line.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from app.models.schemas import OCRRegion

WHITE = 225
# So much of what is around a text is paper, and so much of that is in one piece, where it stands in a balloon.
PAPER, OWN = 0.3, 0.7
# A text with less of that paper around it is outside. Columns at the edge of a balloon keep half or more.
OUTSIDE = 0.2
# Lettering that stands on the line has some. It is told by its size.
ON_THE_LINE, LARGER = 0.6, 1.6

# The border of a panel is a straight line that is dark nearly all along both texts. No letter is.
INK, UNBROKEN = 150, 0.95

Bounds = tuple[float, float, float, float]


def _size(text: OCRRegion) -> float:
    return min(text.box.width, text.box.height)


def _bounds(text: OCRRegion) -> Bounds:
    box = text.box
    return box.x, box.y, box.x + box.width, box.y + box.height


def _crosses(one: Bounds, other: Bounds, pixels: np.ndarray) -> bool:
    first, second = sorted((one, other), key=lambda bounds: bounds[1])
    left, _, right, bottom = first
    below = second[1]
    side = min(side for a, b, c, d in (first, second) for side in (c - a, d - b))
    # A letter may touch the border, and the border goes on beside them, unlike the last stroke of エ.
    between = pixels[max(0, int(bottom - side / 4)):int(below + side / 4) + 1,
                     max(0, int(min(left, second[0]) - side / 2)):int(max(right, second[2]) + side / 2) + 1]
    if below < bottom or min(between.shape, default=0) < 5:
        return False
    dark = (cv2.erode(between, np.ones((3, 1), np.uint8)) < INK).mean(axis=1)
    line = np.flatnonzero(dark >= UNBROKEN)
    return bool(len(line)) and dark[:line[0]].min(initial=1) < 0.7 and dark[line[0]:].min(initial=1) < 0.7


def border_in_gap(one: Bounds, other: Bounds, pixels: np.ndarray) -> bool:
    """Whether the border of a panel runs through the gap between two places, of which one is below or beside the other."""
    return _crosses(one, other, pixels) or _crosses(
        (one[1], one[0], one[3], one[2]), (other[1], other[0], other[3], other[2]), pixels.T)


class Outlines:
    def __init__(self, pixels: np.ndarray) -> None:
        self.pixels = pixels
        # Across corners a thin slanted line would let the paper through.
        _, self.labels = cv2.connectedComponents(np.uint8(pixels >= WHITE), connectivity=4)
        self._around = lru_cache(maxsize=None)(self._paper)

    def _paper(self, left: float, top: float, right: float, bottom: float) -> tuple[dict[int, float], float]:
        """The pieces of paper around a place with their shares, and how much of the place is paper."""
        margin = max(4.0, 0.3 * min(right - left, bottom - top))
        area = self.labels[max(0, int(top - margin)):int(bottom + margin) + 1, max(0, int(left - margin)):int(right + margin) + 1]
        pieces, counts = np.unique(area[area > 0], return_counts=True)
        total = int(counts.sum())
        return {int(piece): count / total for piece, count in zip(pieces, counts)}, total / max(1, area.size)

    def _of(self, text: OCRRegion) -> tuple[dict[int, float], float]:
        box = text.box
        return self._around(box.x, box.y, box.x + box.width, box.y + box.height)

    def _border(self, one: OCRRegion, other: OCRRegion) -> bool:
        """Whether a border runs between the middles of two columns or rows.

        The box of large lettering may reach over it, so that the gap between the boxes does not show it.
        """
        a, b, pixels = one.box, other.box, self.pixels
        for box in (a, b):
            inside = pixels[max(0, int(box.y)):int(box.y + box.height) + 1, max(0, int(box.x)):int(box.x + box.width) + 1]
            if not inside.size or np.median(inside) < INK:
                # Light letters on black, where the ground itself would be the line.
                return False
        spans = [(a.x, a.y, a.width, a.height), (b.x, b.y, b.width, b.height)]
        if one.orientation != "vertical":
            spans, pixels = [(y, x, height, width) for x, y, width, height in spans], pixels.T
        first, last = sorted(int(x + width / 2) for x, _, width, _ in spans)
        top = max(0, int(min(y for _, y, _, _ in spans)))
        bottom = int(max(y + height for _, y, _, height in spans)) + 1
        between = pixels[top:bottom, max(0, first):last + 1]
        if min(between.shape, default=0) < 5:
            return False
        # A border that leans a little is still one line.
        dark = (cv2.erode(between, np.ones((1, 3), np.uint8)) < INK).mean(axis=0)
        line = np.flatnonzero(dark >= UNBROKEN)
        # Dark ground is no line: there is something lighter on both sides.
        return bool(len(line)) and dark[:line[0]].min(initial=1) < 0.7 and dark[line[-1] + 1:].min(initial=1) < 0.7

    def between(self, one: OCRRegion, other: OCRRegion) -> bool:
        if border_in_gap(_bounds(one), _bounds(other), self.pixels) or one.orientation == other.orientation and self._border(one, other):
            return True
        larger = max(_size(one), _size(other)) >= LARGER * min(_size(one), _size(other))
        for inside, beside in ((one, other), (other, one)):
            pieces, paper = self._of(inside)
            if paper < PAPER:
                continue
            own = max(pieces, key=pieces.__getitem__)
            if pieces[own] >= OWN and self._of(beside)[0].get(own, 0.0) < (ON_THE_LINE if larger else OUTSIDE):
                return True
        return False
