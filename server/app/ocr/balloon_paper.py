"""Erase a text by painting the paper of its balloon.

Between the outline of a balloon there is only paper and lettering, so nothing
has to be guessed: not the artwork, and not which faint pixels are ink.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.models.schemas import OCRRegion
from app.ocr.detector import source_polygons
from app.ocr.overlay_background import OverlayBackgroundClassifier
from app.ocr.small_balloon import small_balloon
from app.ocr.text_layout import balloon_area, filled, letter_size, own_share

# The outline and its soft edge stay untouched.
OUTLINE = 3
# Compression blurs letters this far, in letters, beyond their OCR outline.
BLUR = 0.3
# Ruby and dots that the OCR missed lie this close to their text, in letters.
COMPANION = 0.9
# Lettering differs from the paper by more than this.
INK = 40
# Screened grey paper varies by this much around its usual tone.
GRAIN = 14
# A text with less than this inside an even area only touches it: that area is
# a gap in the artwork, not a balloon.
MINIMUM_INSIDE = 0.7
# Marks larger than this, in letters, are drawings, not missed lettering.
DRAWING = 1.3
# Paper with more drawings than this is a panel rather than a balloon.
MOST_DRAWINGS = 0.1
# The whole inside is painted in one tone when all but this share has that tone.
UNEVEN = 0.02
EVEN = 6
# Share of paper next to a letter that shows the letter stands on it.
SURROUNDED = 0.5


@dataclass(frozen=True)
class BalloonPaper:
    left: int
    top: int
    interior: np.ndarray
    colors: np.ndarray
    tone: np.ndarray
    # The balloon with everything drawn on it, up to its outline.
    whole: np.ndarray
    # A small balloon in a line of its own: what is outside belongs to that line.
    closed: bool = False

    def inside(self, left: int, top: int, width: int, height: int) -> np.ndarray:
        """Which pixels of a crop of the page may be painted."""
        result = np.zeros((height, width), dtype=bool)
        rows, columns = self.interior.shape
        x0, y0 = max(left, self.left), max(top, self.top)
        x1, y1 = min(left + width, self.left + columns), min(top + height, self.top + rows)
        if x1 > x0 and y1 > y0:
            result[y0 - top:y1 - top, x0 - left:x1 - left] = self.interior[y0 - self.top:y1 - self.top, x0 - self.left:x1 - self.left]
        return result

    def paint(self, count: int) -> np.ndarray:
        """Paper for that many pixels, with the grain of the original."""
        # Plain paper has grain only where compression blurred its letters.
        if np.ptp(np.percentile(self.colors, (25, 75), axis=0), axis=0).max() < 4:
            return np.broadcast_to(self.tone, (count, 3))
        return self.colors[np.random.default_rng(0).integers(0, len(self.colors), count)]


def _ellipse(radius: float) -> np.ndarray:
    size = 2 * max(1, round(radius)) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _polygons(polygons: list, left: int, top: int, shape: tuple[int, int]) -> np.ndarray:
    result = np.zeros(shape, dtype=np.uint8)
    for polygon in polygons:
        points = np.asarray(polygon, dtype=np.float64)
        if points.ndim == 2 and points.shape[1] == 2 and len(points) >= 3 and np.isfinite(points).all():
            cv2.fillPoly(result, [np.rint(points - [left, top]).astype(np.int32)], 1)
    return result


def _within_outline(component: np.ndarray, cut: tuple[bool, bool, bool, bool]) -> np.ndarray:
    """The inside of a balloon, clear of its outline.

    ``cut`` tells where the edge of the picture (left, top, right, bottom) cuts
    it off: there is no outline there, and letters may touch that edge.
    """
    margin = OUTLINE + 1
    padded = cv2.copyMakeBorder(component, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=0)
    # Every turn brings the next side to the left; a cut edge is continued outwards.
    for side in cut:
        if side:
            touching = np.flatnonzero(padded[margin:-margin, margin])
            if len(touching):
                padded[margin + touching[0]:margin + touching[-1] + 1, :margin] = 1
        padded = np.rot90(padded).copy()
    return cv2.erode(filled(padded)[1:-1, 1:-1], _ellipse(OUTLINE))[margin:-margin, margin:-margin] > 0


def find_paper(
    region: OCRRegion, component_id: int | None, classifier: OverlayBackgroundClassifier, pixels: np.ndarray,
) -> BalloonPaper | None:
    """The paper behind a text in a balloon; None on artwork."""
    found = balloon_area(region, component_id, classifier)
    if found is None:
        return None
    component, left, top = found
    height, width = component.shape
    crop = pixels[top:top + height, left:left + width]
    colors = crop[component > 0]
    tone = np.median(colors, axis=0)
    colors = colors[np.abs(colors - tone).max(axis=1) <= GRAIN]
    if not len(colors):
        return None
    interior = _within_outline(component, (left == 0, top == 0, left + width == pixels.shape[1], top + height == pixels.shape[0]))
    closed = small_balloon(region, classifier) is not None
    if component_id is None and not closed:
        # Any even area was good enough for the layout.
        own = _polygons([*source_polygons(region), *region.annotation_polygons], left, top, component.shape)
        enclosed = own[_within_outline(component, (False,) * 4)]
        if not own.any() or np.count_nonzero(enclosed) < MINIMUM_INSIDE * np.count_nonzero(own):
            return None
    return BalloonPaper(left, top, interior, colors, tone.astype(np.uint8), filled(component)[1:-1, 1:-1], closed)


def lettering(
    region: OCRRegion, others: list[OCRRegion], paper: BalloonPaper, pixels: np.ndarray, left: int, top: int,
) -> np.ndarray:
    """What to paint in a crop of the page: a text, its blur and its missed ruby."""
    shape, size = pixels.shape[:2], letter_size(region)
    own = _polygons([*source_polygons(region), *region.annotation_polygons], left, top, shape)
    other = _polygons([polygon for item in others if item.id != region.id
                       for polygon in [*source_polygons(item), *item.annotation_polygons]], left, top, shape)
    theirs = (cv2.dilate(other, _ellipse(2)) > 0) & (own == 0)
    inside = paper.inside(left, top, shape[1], shape[0]) & ~theirs
    area = cv2.dilate(own, _ellipse(size * BLUR)) > 0
    ink = np.uint8((np.abs(pixels.astype(np.int16) - paper.tone).max(axis=2) > INK) & inside)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    close = np.bincount(labels[cv2.dilate(own, _ellipse(size * COMPANION)) > 0], minlength=count)
    companions = (stats[:, 2:4].max(axis=1) <= size * 1.3) & (close > 0.5 * stats[:, 4])
    companions[0] = False
    area |= cv2.dilate(np.uint8(companions[labels]), _ellipse(OUTLINE)) > 0
    return area & inside


def stroke_ends(paper: BalloonPaper, pixels: np.ndarray, painted: np.ndarray) -> np.ndarray:
    """Letters that are mostly painted, with their edges; never the outline."""
    ink = np.uint8(np.abs(pixels.astype(np.int16) - paper.tone).max(axis=2) > INK)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    letters = np.bincount(labels[painted], minlength=count) > 0.5 * stats[:, 4]
    letters[0] = False
    return cv2.dilate(np.uint8(letters[labels]), _ellipse(1)) > 0


def rest_of_balloon(region: OCRRegion, others: list[OCRRegion], paper: BalloonPaper, pixels: np.ndarray) -> np.ndarray:
    """What else of this text's part of the balloon to paint, in the paper's own frame.

    The inside of a balloon is one tone, so painting all of it also removes what
    no detector saw. Drawings on it stay, and so does everything that is
    connected to the outline.
    """
    height, width = paper.whole.shape
    crop = pixels[paper.top:paper.top + height, paper.left:paper.left + width]
    size = letter_size(region)
    away = np.abs(crop.astype(np.int16) - paper.tone).max(axis=2)
    texts = _polygons([polygon for item in [region, *others] for polygon in [*source_polygons(item), *item.annotation_polygons]],
                      paper.left, paper.top, (height, width))
    texts = cv2.dilate(texts, _ellipse(size * BLUR))
    blank = paper.interior & (texts == 0) & (away <= INK)
    even = np.count_nonzero(away[blank] > EVEN) <= UNEVEN * np.count_nonzero(blank)
    # Everything outside the balloon is one mark, and so is what touches it.
    # The dots of screened paper are no marks.
    marks = cv2.copyMakeBorder(np.uint8((away > (GRAIN if even else INK)) | (paper.whole == 0)), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(marks, connectivity=8)
    outside = labels[0, 0]
    labels = labels[1:-1, 1:-1]
    lettering_share = np.bincount(labels[texts > 0], minlength=count) / np.maximum(1, stats[:, 4])
    drawing = (stats[:, 2:4].max(axis=1) > DRAWING * size) & (lettering_share < 0.5)
    drawing[[0, outside]] = False
    drawn = drawing[labels]
    room = paper.interior & own_share(region, others, paper.whole, paper.left, paper.top)
    inside = np.count_nonzero(paper.interior)
    if not inside or np.count_nonzero(drawn & paper.interior) > MOST_DRAWINGS * inside:
        return np.zeros((height, width), dtype=bool)
    if not even:
        # Shaded or screened paper: only the marks themselves.
        small = (labels > 0) & (labels != outside) & ~drawn
        room &= cv2.dilate(np.uint8(small), _ellipse(OUTLINE)) > 0
    return room & (cv2.dilate(np.uint8(drawn | (labels == outside)), _ellipse(2)) == 0)


def letters_outside(
    paper: BalloonPaper, pixels: np.ndarray, ink: np.ndarray, left: int, top: int, size: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Letters that are not on the paper that was found around their text.

    Shading on a scroll or the soft end of a banner can hide a part of the
    paper, and half a sentence would survive the translation. The first result
    holds letters that paper surrounds nevertheless; the second, those that must
    be redrawn. The outline may pass right beside such a letter and stays.
    """
    height, width = ink.shape
    found = np.zeros((height, width), dtype=np.uint8)
    rows, columns = paper.whole.shape
    x0, y0 = max(left, paper.left), max(top, paper.top)
    x1, y1 = min(left + width, paper.left + columns), min(top + height, paper.top + rows)
    if x1 > x0 and y1 > y0:
        found[y0 - top:y1 - top, x0 - left:x1 - left] = paper.whole[y0 - paper.top:y1 - paper.top, x0 - paper.left:x1 - paper.left]
    surrounded, beyond = np.zeros((2, height, width), dtype=bool)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(ink > 0), connectivity=8)
    outside = np.bincount(labels[found == 0], minlength=count) > 0.5 * stats[:, 4]
    outside[0] = False
    if not outside.any():
        return surrounded, beyond
    for label in np.flatnonzero(outside):
        letter = np.uint8(labels == label)
        around = (cv2.dilate(letter, _ellipse(OUTLINE)) > 0) & (labels == 0)
        (surrounded if found[around].mean() >= SURROUNDED else beyond)[letter > 0] = True
    _, marks = cv2.connectedComponents(np.uint8(np.abs(pixels.astype(np.int16) - paper.tone).max(axis=2) > INK), connectivity=8)
    others = (marks > 0) & ~np.isin(marks, marks[surrounded])
    halo = (cv2.dilate(np.uint8(surrounded), _ellipse(OUTLINE)) > 0) & (cv2.dilate(np.uint8(others), _ellipse(1)) == 0)
    return (surrounded | halo,
            cv2.dilate(np.uint8(beyond), _ellipse(size * BLUR)) > 0)
