"""Cut detected lines that run through two dialogues printed above each other.

Where two balloons join, the last column of the upper text can end right above
a column of the lower one. The detector then returns both as a single line, and
the box of the upper dialogue covers the lower one, which is read twice.
"""
from __future__ import annotations

import logging

import numpy as np

from app.models.schemas import Box, OCRRegion
from app.ocr.letter_size import units

logger = logging.getLogger(__name__)

INK = 150
# All in letters: how far apart neighbouring columns are, how far the columns of
# one dialogue reach, how exactly their starts line up, what must remain of a
# line on both sides of a cut, and how far the cut may be from the lower text.
BESIDE = 1.0
DIALOGUE = 5.0
LEVEL = 0.6
SHORTEST = 1.5
NEAR = 0.7
# No two letters of one sentence are this far apart.
CLEAR_GAP = 0.6


def _bottom(region: OCRRegion) -> float:
    return region.box.y + region.box.height


def _letter(region: OCRRegion) -> float:
    return min(region.box.width, region.box.height / max(1.0, units(region.source_text)))


def _apart(line: OCRRegion, other: OCRRegion) -> float:
    """Horizontal gap to another column; infinite above or below the line itself."""
    a, b = line.box, other.box
    gap = max(a.x, b.x) - min(a.x + a.width, b.x + b.width)
    return gap if gap >= -0.5 * min(a.width, b.width) else float("inf")


def _blank_rows(line: OCRRegion, others: list[OCRRegion], pixels: np.ndarray) -> list[tuple[int, int]]:
    """Where the line has no ink of its own, as first and last row."""
    box = line.box
    left, top = max(0, int(box.x)), max(0, int(box.y))
    ink = pixels[top:int(_bottom(line)) + 1, left:int(box.x + box.width) + 1] < INK
    for other in others:
        # The boxes of slanted columns and those with ruby overlap a little.
        area = other.box
        ink[max(0, int(area.y) - top):max(0, int(_bottom(other)) + 1 - top),
            max(0, int(area.x) - left):max(0, int(area.x + area.width) + 1 - left)] = False
    edges = np.flatnonzero(np.diff(np.pad((~ink.any(axis=1)).astype(np.int8), 1)))
    return [(top + int(first), top + int(last)) for first, last in zip(edges[::2], edges[1::2])]


def _find_cut(line: OCRRegion, lines: list[OCRRegion], pixels: np.ndarray) -> tuple[int, int] | None:
    letter, top, bottom = _letter(line), line.box.y, _bottom(line)
    if line.box.height < 2 * SHORTEST * letter:
        return None
    around = [(other, _apart(line, other)) for other in lines if other is not line]
    around = [(other, gap) for other, gap in around if gap <= DIALOGUE * letter]
    level = [(other, gap) for other, gap in around if abs(other.box.y - top) <= LEVEL * letter]
    for start in sorted({other.box.y for other, gap in around if gap <= BESIDE * letter}):
        if not top + SHORTEST * letter <= start <= bottom - SHORTEST * letter:
            continue
        above = [gap for other, gap in level if _bottom(other) <= start]
        below = [gap for other, gap in around if abs(other.box.y - start) <= LEVEL * letter]
        if not above or min(above) > BESIDE * letter:
            continue
        blank = [(first, last) for first, last in _blank_rows(line, [other for other, _ in around], pixels)
                 if first > top and last < bottom and first <= start + NEAR * letter and last >= start - NEAR * letter]
        if not blank:
            continue
        widest = max(blank, key=lambda rows: rows[1] - rows[0])
        if widest[1] - widest[0] >= CLEAR_GAP * letter:
            return widest
        # A single column beside it may have been found in two parts. When all
        # columns break at one height, a new dialogue starts there.
        if len(above) >= 2 and len(below) >= 2:
            return min(blank, key=lambda rows: abs(rows[1] - start))
    return None


def part_of(polygon: list[list[float]], first: float, last: float) -> list[list[float]]:
    """What a polygon has between two heights."""
    for limit, sign in ((first, 1), (last, -1)):
        kept: list[list[float]] = []
        for (x0, y0), (x1, y1) in zip(polygon, [*polygon[1:], *polygon[:1]]):
            if (y0 - limit) * sign >= 0:
                kept.append([x0, y0])
            if (y0 - limit) * (y1 - limit) < 0:
                kept.append([x0 + (x1 - x0) * (limit - y0) / (y1 - y0), limit])
        polygon = kept
    return polygon


def _cut(line: OCRRegion, rows: tuple[int, int]) -> list[OCRRegion]:
    from app.ocr.detector import source_polygons

    outline = source_polygons(line)[0]
    spans = ((line.box.y, rows[0] + 1.0), (rows[1] - 1.0, _bottom(line)))
    # Only a stand-in: the dialogue is read again from the picture.
    share = (spans[0][1] - spans[0][0]) / sum(last - first for first, last in spans)
    letters = max(1, min(len(line.source_text) - 1, round(len(line.source_text) * share)))
    parts = []
    for name, (first, last), text in zip(("upper", "lower"), spans, (line.source_text[:letters], line.source_text[letters:])):
        polygon = part_of(outline, first, last)
        xs, ys = [point[0] for point in polygon], [point[1] for point in polygon]
        parts.append(line.model_copy(update={
            "id": f"{line.id}-{name}", "source_text": text, "polygon": polygon, "source_polygons": [polygon],
            "box": Box(x=min(xs), y=min(ys), width=max(xs) - min(xs), height=max(ys) - min(ys)),
            "annotation_polygons": [other for other in line.annotation_polygons
                                    if (sum(point[1] for point in other) / len(other) < rows[0]) == (name == "upper")],
            "reading_hints": [hint for hint in line.reading_hints if hint.base_text in text],
        }))
    return parts


def cut_joined_lines(regions: list[OCRRegion], pixels: np.ndarray) -> list[OCRRegion]:
    """Every line belongs to one dialogue afterwards."""
    from app.ocr.detector import source_polygons

    def is_line(region: OCRRegion) -> bool:
        return (region.orientation == "vertical" and len(region.source_text) >= 2
                and len(source_polygons(region)) == 1 and len(source_polygons(region)[0]) >= 3)

    lines = [region for region in regions if region.orientation == "vertical"]
    result: list[OCRRegion] = []
    waiting = list(regions)
    while waiting:
        region = waiting.pop(0)
        rows = _find_cut(region, lines, pixels) if is_line(region) else None
        if rows is None:
            result.append(region)
            continue
        upper, lower = _cut(region, rows)
        logger.info("Cut a line that ran through two dialogues")
        lines = [upper if line is region else line for line in lines] + [lower]
        result.append(upper)
        waiting.insert(0, lower)
    return result
