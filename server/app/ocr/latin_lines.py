"""Group the lines of dialogue on pages lettered in Latin script.

English lettering is set in centred rows with room between them, while the rows
of a Japanese horizontal text touch. The rules for one join the balloons of the
other or tear them apart, so pages lettered in Latin script are grouped here and
Japanese pages never are.
"""
from __future__ import annotations

import re
from statistics import median

import cv2
import numpy as np
from PIL import Image

from app.models.schemas import Box, OCRRegion
from app.ocr.joined_lines import part_of

# Raise it when the rules below change: stored pages in Latin script are then read again.
LATIN_ROWS_VERSION = 1
_ASIAN = re.compile(r"[가-힣ぁ-ゖァ-ヺ㐀-䶿一-鿿々]")
_LATIN = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")
# A few letters are misread on every page, and sound effects are often left in
# the original script. Dialogue in it is more than this share of a page.
ASIAN_SHARE = 0.1


def is_unlettered(text: str) -> bool:
    """Numbers and marks, which say nothing alone but can be a row of a dialogue."""
    return bool(re.fullmatch(r"[\d\s.,:%$!?\"'-]*[\d!?][\d\s.,:%$!?\"'-]*", text))


def is_latin_page(regions: list[OCRRegion]) -> bool:
    text = "".join(region.source_text for region in regions)
    latin, asian = len(_LATIN.findall(text)), len(_ASIAN.findall(text))
    return latin > 0 and asian <= ASIAN_SHARE * (latin + asian)


# All in heights of a line: how far below one row the next one starts, measured
# between their middles, and how far apart two pieces of one row are.
NEAREST_ROW, FARTHEST_ROW = 0.45, 1.45
SAME_ROW = 0.35
# The detector cuts a row in two only between words, and at one height.
WORD_GAP, LEVEL = 0.3, 0.2
# Rows of one dialogue have letters of one size and share this much width.
SAME_SIZE = 1.6
SHARED_WIDTH = 0.5
# They are centred, or start or end below each other.
CENTRED = 1.5
FLUSH = 0.6
# A new balloon starts after a wider step than the others in the group, or after
# a slightly wider one that also moves the middle of the rows sideways.
WIDE_STEP = 1.3
WIDER_STEP, SIDEWAYS = 1.12, 0.5
# From this many on, the steps between rows tell what is usual on a page.
FEWEST_STEPS = 6


def _middle(region: OCRRegion) -> tuple[float, float]:
    box = region.box
    return box.x + box.width / 2, box.y + box.height / 2


def _aside(a: Box, b: Box) -> tuple[float, float]:
    """How far two rows are from sharing a middle, and from sharing an edge."""
    left, right = abs(a.x - b.x), abs(a.x + a.width - b.x - b.width)
    return abs(a.x + a.width / 2 - b.x - b.width / 2), min(left, right)


def _belongs(first: OCRRegion, second: OCRRegion, pixels: np.ndarray | None) -> bool:
    """Whether two rows can be neighbours in one dialogue."""
    a, b = first.box, second.box
    if max(a.height, b.height) > SAME_SIZE * min(a.height, b.height):
        return False
    height = (a.height + b.height) / 2
    apart = abs(_middle(first)[1] - _middle(second)[1]) / height
    shared = min(a.x + a.width, b.x + b.width) - max(a.x, b.x)
    if apart <= SAME_ROW:
        return apart <= LEVEL and -shared <= WORD_GAP * height and not _outline_between(a, b, True, pixels)
    middle, edge = _aside(a, b)
    return (NEAREST_ROW <= apart <= FARTHEST_ROW and shared >= SHARED_WIDTH * min(a.width, b.width)
            and (middle <= CENTRED * height or edge <= FLUSH * height)
            and not _outline_between(a, b, False, pixels))


def _outline_between(a: Box, b: Box, beside: bool, pixels: np.ndarray | None) -> bool:
    """Whether a line is drawn between two rows, from one side to the other."""
    if pixels is None:
        return False
    if beside:
        a, b = sorted((a, b), key=lambda box: box.x)
        marks = _marks(pixels, a.x + a.width - 0.5 * a.height, max(a.y, b.y),
                       b.x + 0.5 * b.height, min(a.y + a.height, b.y + b.height)).T
    else:
        a, b = sorted((a, b), key=lambda box: box.y)
        marks = _marks(pixels, max(a.x, b.x), a.y + a.height / 2, min(a.x + a.width, b.x + b.width), b.y + b.height / 2)
    if min(marks.shape) < 3:
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats(marks, connectivity=8)
    return bool((stats[1:, 2] >= 0.95 * marks.shape[1]).any())


def _rows(group: list[OCRRegion]) -> list[list[OCRRegion]]:
    """The rows of a dialogue from the top, each from left to right."""
    rows: list[list[OCRRegion]] = []
    for region in sorted(group, key=lambda region: _middle(region)[1]):
        if rows and _middle(region)[1] - _middle(rows[-1][0])[1] <= SAME_ROW * region.box.height:
            rows[-1].append(region)
        else:
            rows.append([region])
    return [sorted(row, key=lambda region: region.box.x) for row in rows]


def _around(regions: list[OCRRegion]) -> Box:
    left, top = min(region.box.x for region in regions), min(region.box.y for region in regions)
    return Box(x=left, y=top, width=max(region.box.x + region.box.width for region in regions) - left,
               height=max(region.box.y + region.box.height for region in regions) - top)


def _steps(boxes: list[Box]) -> tuple[list[float], float]:
    """The way from each row to the next, and the height of a row."""
    return ([b.y + b.height / 2 - a.y - a.height / 2 for a, b in zip(boxes, boxes[1:])],
            median(box.height for box in boxes))


def _part_balloons(group: list[OCRRegion], page_step: float | None) -> list[list[OCRRegion]]:
    """Cut a group where the rows of one balloon end and those of the next start.

    ``page_step`` is the usual step of the page in heights of a row. Two rows
    have nothing else to compare theirs with.
    """
    rows = _rows(group)
    boxes = [_around(row) for row in rows]
    steps, height = _steps(boxes)
    if len(rows) == 2 and page_step and steps[0] > WIDE_STEP * page_step * height:
        return [rows[0], rows[1]]
    if len(rows) < 3:
        return [group]
    widest = max(range(len(steps)), key=steps.__getitem__)
    usual = median(steps[:widest] + steps[widest + 1:])
    middle, edge = _aside(_around([region for row in rows[:widest + 1] for region in row]),
                          _around([region for row in rows[widest + 1:] for region in row]))
    moved = middle > SIDEWAYS * height and edge > SIDEWAYS * height
    if steps[widest] <= (WIDER_STEP if moved else WIDE_STEP) * usual:
        return [group]
    parts = (rows[:widest + 1], rows[widest + 1:])
    return [balloon for part in parts for balloon in _part_balloons([region for row in part for region in row], page_step)]


def group_rows(rows: list[OCRRegion], pixels: np.ndarray | None = None) -> list[list[OCRRegion]]:
    groups: list[list[OCRRegion]] = []
    for row in rows:
        near = [group for group in groups if any(_belongs(row, other, pixels) for other in group)]
        groups = [group for group in groups if group not in near] + [[row, *(other for group in near for other in group)]]
    usual = []
    for group in groups:
        steps, height = _steps([_around(row) for row in _rows(group)])
        usual.extend(step / height for step in steps)
    page_step = median(usual) if len(usual) >= FEWEST_STEPS else None
    return [balloon for group in groups for balloon in _part_balloons(group, page_step)]


# Lettering differs from the paper around it by more than this.
INK = 60
# Two words of one sentence are closer together than this.
CLEAR_GAP = 0.5
# How far the gap in a row may be from the gap between its neighbours, and what
# must remain of the row on both sides.
NEAR = 0.4
SHORTEST = 1.2


def _marks(pixels: np.ndarray, left: float, top: float, right: float, bottom: float) -> np.ndarray:
    """What is drawn or lettered on the paper of an area."""
    area = pixels[max(0, round(top)):max(0, round(bottom)), max(0, round(left)):max(0, round(right))]
    if not area.size:
        return np.zeros((0, 0), dtype=np.uint8)
    return np.uint8(np.abs(area.astype(np.int16) - int(np.median(area))) > INK)


def _find_gap(row: OCRRegion, first: float, last: float, pixels: np.ndarray) -> tuple[float, float] | None:
    """The widest gap between two words of a row that starts between two columns."""
    box = row.box
    marks = _marks(pixels, box.x, box.y, box.x + box.width, box.y + box.height)
    if not marks.size:
        return None
    # An outline between two balloons is no letter: it runs through the row.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(marks, connectivity=8)
    outlines = (stats[:, 3] >= 0.95 * marks.shape[0]) & (stats[:, 2] <= 0.8 * marks.shape[0])
    outlines[0] = False
    marks[outlines[labels]] = 0
    edges = np.flatnonzero(np.diff(np.pad((~marks.any(axis=0)).astype(np.int8), 1)))
    gaps = [(box.x + float(a), box.x + float(b)) for a, b in zip(edges[::2], edges[1::2])
            if a > 0 and b < marks.shape[1] and box.x + b >= first and box.x + a <= last]
    widest = max(gaps, key=lambda gap: gap[1] - gap[0], default=None)
    return widest if widest and widest[1] - widest[0] >= CLEAR_GAP * box.height else None


def _cut(row: OCRRegion, gap: tuple[float, float]) -> list[OCRRegion]:
    from app.ocr.detector import source_polygons

    box, words = row.box, row.source_text.split()
    share = ((gap[0] + gap[1]) / 2 - box.x) / box.width
    lengths = np.cumsum([len(word) + 1 for word in words])
    count = 1 + int(np.abs(lengths[:-1] / lengths[-1] - share).argmin())
    outline = [[y, x] for x, y in source_polygons(row)[0]]
    parts = []
    for name, (left, right), text in zip(
        ("left", "right"), ((box.x, gap[0] + 1), (gap[1] - 1, box.x + box.width)), (words[:count], words[count:]),
    ):
        polygon = [[x, y] for y, x in part_of(outline, left, right)]
        xs, ys = [point[0] for point in polygon], [point[1] for point in polygon]
        parts.append(row.model_copy(update={
            "id": f"{row.id}-{name}", "source_text": " ".join(text), "polygon": polygon, "source_polygons": [polygon],
            "box": Box(x=min(xs), y=min(ys), width=max(xs) - min(xs), height=max(ys) - min(ys)),
        }))
    return parts


def cut_joined_rows(rows: list[OCRRegion], pixels: np.ndarray) -> list[OCRRegion]:
    """Where two balloons join, a row of each can be read as a single one."""
    from app.ocr.detector import source_polygons

    def find(row: OCRRegion) -> tuple[float, float] | None:
        box = row.box
        near = [other.box for other in rows if other is not row
                and NEAREST_ROW * box.height <= abs(_middle(other)[1] - _middle(row)[1]) <= FARTHEST_ROW * box.height]
        reach, short = NEAR * box.height, SHORTEST * box.height
        for left in near:
            for right in near:
                first, last = left.x + left.width, right.x
                if last <= first or not box.x + short <= (first + last) / 2 <= box.x + box.width - short:
                    continue
                gap = _find_gap(row, first - reach, last + reach, pixels)
                if gap:
                    return gap
        return None

    result = []
    for row in rows:
        gap = find(row) if len(row.source_text.split()) > 1 and len(source_polygons(row)) == 1 else None
        result.extend(_cut(row, gap) if gap else [row])
    return result


# Regions with this name are complete dialogues already.
MERGED = "dialogue-"
_LETTERS = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]")
_ALONE = re.compile(r"\W*[IAO]\W*")
SURE = 0.9


# A machine part or a pattern that was taken for letters is read with less.
LEGIBLE = 0.6


# Rows are joined by their height on the page, which mixes up those of a text
# that is turned further than this, in degrees.
JOINED_LEVEL = 12


def without_illegible(regions: list[OCRRegion]) -> list[OCRRegion]:
    """Leave what was hardly read on a page in Latin script as it is drawn."""
    def legible(region: OCRRegion) -> bool:
        turned = writing_angle(region) if len(region.source_polygons) > 1 else None
        return region.confidence >= LEGIBLE and not (turned and abs(turned[0]) > JOINED_LEVEL)

    return [region for region in regions if legible(region)] if is_latin_page(regions) else regions


# Writing on signs and banners that is turned this far, in degrees, is translated at its angle.
LEAST_ANGLE, MOST_ANGLE = 4, 50


def writing_angle(region: OCRRegion) -> tuple[float, Box] | None:
    """How far a horizontal text is turned clockwise, and its box before that.

    The box is turned around its own middle.
    """
    sides, corners = [], []
    for polygon in region.source_polygons:
        points = np.asarray(polygon, dtype=np.float64)
        if points.shape != (4, 2):
            return None
        following = np.roll(points, -1, axis=0) - points
        side = following[np.hypot(*following.T).argmax()]
        sides.append(side if side[0] >= 0 else -side)
        corners.append(points)
    if not sides:
        return None
    angles = [np.degrees(np.arctan2(y, x)) for x, y in sides]
    angle = float(np.average(angles, weights=[np.hypot(*side) for side in sides]))
    if not LEAST_ANGLE <= abs(angle) <= MOST_ANGLE or max(angles) - min(angles) > 2 * LEAST_ANGLE:
        return None
    cosine, sine = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    points = np.concatenate(corners)
    level = points @ np.array([[cosine, -sine], [sine, cosine]])
    (left, top), (right, bottom) = level.min(axis=0), level.max(axis=0)
    x, y = (left + right) / 2 * np.array([cosine, sine]) + (top + bottom) / 2 * np.array([-sine, cosine])
    return angle, Box(x=x - (right - left) / 2, y=y - (bottom - top) / 2, width=right - left, height=bottom - top)


def _joined_text(rows: list[list[OCRRegion]]) -> str:
    text = ""
    for row in rows:
        part = " ".join(region.source_text.strip() for region in row)
        # A word goes on after a hyphen. It stays, because "two-person" needs it.
        text += part if not text or re.search(r"\w-$", text) else f" {part}"
    return text


def _is_dialogue(group: list[OCRRegion]) -> bool:
    text = "".join(region.source_text for region in group)
    letters = _LETTERS.findall(text)
    if not _LATIN.search(text):
        return False
    if len(letters) == 1:
        return bool(_ALONE.fullmatch(text)) and group[0].confidence >= SURE
    return len(letters) > 2 or sum(region.confidence for region in group) >= 0.75 * len(group)


def merge_rows(regions: list[OCRRegion], image: Image.Image | None) -> tuple[list[OCRRegion], list[OCRRegion]]:
    """The dialogues of a page in Latin script, and the regions that are none."""
    from app.ocr.detector import source_polygons

    finished, rows, rest = [], [], []
    for region in regions:
        letters = len(_LETTERS.findall(region.source_text))
        # A lone "I" is higher than wide.
        upright = region.orientation == "vertical" and letters > 1
        if upright or not (_LATIN.search(region.source_text) or not _ASIAN.search(region.source_text)):
            rest.append(region)
        elif region.id.startswith(MERGED):
            finished.append(region)
        elif region.confidence >= (0.8 if letters <= 3 else 0) and (letters != 1 or region.confidence >= SURE):
            rows.append(region.model_copy(update={"orientation": "horizontal"}))
    pixels = None
    if image is not None:
        pixels = np.asarray(image.convert("L"))
        rows = cut_joined_rows(rows, pixels)
    for group in group_rows(rows, pixels):
        if not _is_dialogue(group):
            continue
        ordered = _rows(group)
        parts = [region for row in ordered for region in row]
        finished.append(OCRRegion(
            id=MERGED, source_text=_joined_text(ordered), confidence=sum(region.confidence for region in parts) / len(parts),
            box=_around(parts), polygon=[], source_polygons=[polygon for region in parts for polygon in source_polygons(region)],
            script_candidate="latin", orientation="horizontal",
            source_font_size=median(region.source_font_size or region.box.height for region in parts),
        ))
    return finished, rest
