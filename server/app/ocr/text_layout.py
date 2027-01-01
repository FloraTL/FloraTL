"""Describe the room a translation has inside its speech balloon."""
from __future__ import annotations

import math

import cv2
import numpy as np

from app.models.schemas import Box, LayoutShape, OCRRegion
from app.ocr.overlay_background import OverlayBackgroundClassifier, is_screentone
from app.ocr.small_balloon import small_balloon

# The shape is sent as this many horizontal strips at most.
MAXIMUM_ROWS = 64
# Two joined balloons are told apart where the white area narrows to this share
# of the depth around either text.
NECK_LEVELS = (0.4, 0.55, 0.7, 0.8)
# A wide joint is found on the outline instead, looked at in this many points.
OUTLINE_POINTS = 160
# The way around the outline between both ends of a joint, as a share of it all.
SMALLEST_BALLOON = 0.12
# How much a long way around the outline makes up for a long line.
AROUND = 0.25
# Slanted lines of text may reach across a joint a little.
TEXT_ON_ITS_SIDE = 0.85
# A balloon the classifier does not know (grey, cut off by the edge of the
# picture, or shared by many texts) is looked for within this many letters.
SEARCH_LETTERS = 14
# Paper of one balloon varies by this much, mostly from JPEG compression.
PAPER_TOLERANCE = 12
DARKEST_PAPER = 140
# A shout has lines that point at it instead of an outline. The gaps between
# them count as closed when narrower than twice these shares of a letter; the
# smallest that holds is used.
GAPS = (0.3, 0.45, 0.6, 0.8, 1.0)
SHOUT_LETTERS = 10
SHOUT_PAPER = 235
SMALLEST_PAPER = 0.45
# White between drawings is ragged, or hardly larger than the text itself.
SHOUT_ROOM = 1.3
SHOUT_ROUND = 0.8
# Drawings also leave white room. A shout has nothing but paper around its text,
# and at least this many separate lines around it, which run towards its middle.
CLEAN_AROUND = 0.95
SHOUT_LINES = 14
SHOUT_LINE_INK = 150
AWAY_FROM_MIDDLE = 0.35
# Looked at this many letters outside the room, past the thin ends of the lines.
BESIDE_LINES = 0.9


def _box_distance(box: Box, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    dx = np.maximum(np.maximum(box.x - xs, xs - box.x - box.width), 0)
    dy = np.maximum(np.maximum(box.y - ys, ys - box.y - box.height), 0)
    return np.hypot(dx, dy)


def _deepest(depth: np.ndarray, box: Box, left: int, top: int) -> tuple[float, tuple[int, int]]:
    """Depth and position of the point inside the box farthest from an outline."""
    x0, y0 = max(0, int(box.x - left)), max(0, int(box.y - top))
    part = depth[y0:max(0, int(box.y - top + box.height)), x0:max(0, int(box.x - left + box.width))]
    if not part.size:
        return 0.0, (0, 0)
    row, column = np.unravel_index(int(part.argmax()), part.shape)
    return float(part[row, column]), (y0 + int(row), x0 + int(column))


def _neck_sides(depth: np.ndarray, first: Box, second: Box, left: int, top: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Distance of every pixel to either balloon, when two of them are joined."""
    (a, at_a), (b, at_b) = _deepest(depth, first, left, top), _deepest(depth, second, left, top)
    for level in NECK_LEVELS:
        threshold = min(a, b) * level
        if threshold < 1:
            return None
        _, labels = cv2.connectedComponents(np.uint8(depth > threshold), connectivity=8)
        if labels[at_a] != labels[at_b]:
            return tuple(cv2.distanceTransform(np.uint8(labels != labels[at]), cv2.DIST_L2, 5) for at in (at_a, at_b))
    return None


def _joint(outline: np.ndarray, first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Two points of the outline between which the balloons of both texts are joined.

    Two balloons meet at notches, so it is the shortest line that parts the
    texts, unless a slightly longer one cuts off much more than a corner.
    """
    points = outline[::max(1, len(outline) // OUTLINE_POINTS)].astype(np.float64)
    steps = np.hypot(*(np.roll(points, -1, axis=0) - points).T)
    along = np.concatenate([[0.0], np.cumsum(steps)])
    starts, ends = np.triu_indices(len(points), 1)
    around = along[ends] - along[starts]
    around = np.minimum(around, along[-1] - around)
    far = around > along[-1] * SMALLEST_BALLOON
    starts, ends, around = starts[far], ends[far], around[far]
    across = points[ends] - points[starts]

    def on_left(text: np.ndarray) -> np.ndarray:
        """Share of the text on the left of every line."""
        offset = text[None] - points[starts][:, None]
        return (across[:, None, 0] * offset[..., 1] - across[:, None, 1] * offset[..., 0] > 0).mean(axis=1)

    a, b = on_left(first), on_left(second)
    parts = np.maximum(np.minimum(a, 1 - b), np.minimum(1 - a, b)) >= TEXT_ON_ITS_SIDE
    if not parts.any():
        return None
    best = np.flatnonzero(parts)[(np.hypot(*across[parts].T) / around[parts] ** AROUND).argmin()]
    return points[starts[best]], points[ends[best]]


def _corners(region: OCRRegion, left: int, top: int) -> np.ndarray:
    box = region.box
    polygons = region.source_polygons or [[(x, y) for x in (box.x, box.x + box.width) for y in (box.y, box.y + box.height)]]
    return np.array([point for polygon in polygons for point in polygon], dtype=np.float64) - (left, top)


def _is_inside(interior: np.ndarray, box: Box, left: int, top: int) -> bool:
    """Whether most of the text stands on this paper, not only beside it."""
    x, y = int(box.x - left), int(box.y - top)
    part = interior[max(0, y):max(0, y + int(box.height)), max(0, x):max(0, x + int(box.width))]
    return part.sum() >= .5 * box.width * box.height


def _joint_sides(
    interior: np.ndarray, depth: np.ndarray, first: OCRRegion, second: OCRRegion, left: int, top: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Like ``_neck_sides``, for balloons that are joined too widely for a neck."""
    if not _is_inside(interior, second.box, left, top):
        return None
    contours, _ = cv2.findContours(interior, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=cv2.contourArea)[:, 0]
    if len(outline) < 8:
        return None
    joint = _joint(outline, _corners(first, left, top), _corners(second, left, top))
    if joint is None:
        return None
    divided = interior.copy()
    cv2.line(divided, *(tuple(int(value) for value in point) for point in joint), 0, 2)
    _, labels = cv2.connectedComponents(divided, connectivity=4)
    own, theirs = (labels[_deepest(depth, region.box, left, top)[1]] for region in (first, second))
    if not own or not theirs or own == theirs:
        return None
    return tuple(cv2.distanceTransform(np.uint8(labels != label), cv2.DIST_L2, 5) for label in (own, theirs))


def is_known_panel(component_id: int, region: OCRRegion, classifier: OverlayBackgroundClassifier) -> bool:
    if not classifier.texts:
        return False
    found = _known_balloon(component_id, classifier)
    return not _is_glow(found[0], letter_size(region)) and is_panel(*found, classifier)


def _known_balloon(component_id: int, classifier: OverlayBackgroundClassifier) -> tuple[np.ndarray, int, int]:
    left, top, width, height, _ = map(int, classifier.stats[component_id])
    return np.uint8(classifier.labels[top:top + height, left:left + width] == component_id), left, top


# Tails are narrower than this, in letters, and balloons are not.
TAIL = 1.4


def _without_tails(paper: np.ndarray, region: OCRRegion, letter: float, left: int, top: int) -> np.ndarray:
    """The part of connected paper that is as wide as a balloon around the text."""
    # The letters are holes, which would fall apart into tails as well.
    whole = paper.copy()
    for polygon in region.source_polygons:
        points = np.rint(np.asarray(polygon, dtype=np.float64) - (left, top)).astype(np.int32)
        cv2.fillPoly(whole, [points], 1)
    size = 2 * max(1, round(letter * TAIL / 2)) + 1
    body = cv2.morphologyEx(whole, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    _, labels = cv2.connectedComponents(body, connectivity=4)
    box = region.box
    counts = np.bincount(labels[max(0, int(box.y) - top):int(box.y + box.height) - top + 1,
                                max(0, int(box.x) - left):int(box.x + box.width) - left + 1].ravel())
    counts[0] = 0
    return np.uint8((labels == counts.argmax()) & (paper > 0)) if counts.any() else np.zeros_like(paper)


# The outline of an excited balloon is drawn of many short lines, and its paper runs out
# between them, mostly to the floor of the panel. Such a leak is at least this much of the
# paper, more than a tail. What is left fills this share of its hull, as balloons do, and
# has the lines around it, which balloons that are joined have not.
LEAKED, SEALED = 0.35, 0.8


def _hull_share(area: np.ndarray) -> float:
    outline, _ = cv2.findContours(area, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return np.count_nonzero(area) / max(1.0, cv2.contourArea(cv2.convexHull(np.concatenate(outline))))


def _has_lines_around(room: np.ndarray, left: int, top: int, letter: float, pixels: np.ndarray) -> bool:
    beside = math.ceil(letter) + 2
    frame = slice(max(0, top - beside), top + room.shape[0] + beside), slice(max(0, left - beside), left + room.shape[1] + beside)
    view = pixels[frame]
    whole = np.zeros_like(view)
    y, x = top - frame[0].start, left - frame[1].start
    whole[y:y + room.shape[0], x:x + room.shape[1]] = room
    return _lines_point_at(whole, view, letter)


def _without_leaks(
    paper: np.ndarray, left: int, top: int, region: OCRRegion, letter: float,
    classifier: OverlayBackgroundClassifier,
) -> tuple[np.ndarray, int, int] | None:
    """The paper inside an outline with gaps, when it runs out through them."""
    whole, size = paper.copy(), np.count_nonzero(filled(paper))

    def place(box: Box) -> tuple[slice, slice]:
        return (slice(max(0, int(box.y) - top - 2), max(0, int(box.y + box.height) - top + 3)),
                slice(max(0, int(box.x) - left - 2), max(0, int(box.x + box.width) - left + 3)))

    # Letters are no obstacle, but the lines of the outline are.
    for text in [*classifier.texts, region]:
        whole[place(text.box)] = 1
    depth = cv2.distanceTransform(np.pad(whole, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    for gap in GAPS:
        _, labels = cv2.connectedComponents(np.uint8(depth > gap * letter), connectivity=8)
        counts = np.bincount(labels[place(region.box)].ravel(), minlength=1)
        counts[0] = 0
        if not counts.any():
            return None
        room = np.uint8(cv2.distanceTransform(np.uint8(labels != counts.argmax()), cv2.DIST_L2, 5) <= gap * letter) & whole
        area = np.count_nonzero(room)
        if area < SHOUT_ROOM * region.box.width * region.box.height:
            return None
        if area <= (1 - LEAKED) * size and _hull_share(room) >= SEALED and _has_lines_around(room, left, top, letter, classifier.pixels):
            # What holds a text of its own is another balloon.
            if any((whole[place(text.box)] & ~room[place(text.box)] & 1).mean() > 0.5
                   for text in classifier.texts if whole[place(text.box)].size):
                return None
            x, y, width, height = cv2.boundingRect(room)
            return (room & paper)[y:y + height, x:x + width].copy(), left + x, top + y
    return None


# A toned box of up to this many times the size of its text is a caption.
TONED_CAPTION = 4


def _find_balloon(
    region: OCRRegion, letter: float, pixels: np.ndarray, cut_tails: bool = False,
) -> tuple[np.ndarray, int, int] | None:
    """Evenly coloured paper around the text that ends at an outline."""
    box, reach = region.box, letter * SEARCH_LETTERS
    left, top = max(0, int(box.x - reach)), max(0, int(box.y - reach))
    right = min(pixels.shape[1], int(box.x + box.width + reach) + 1)
    bottom = min(pixels.shape[0], int(box.y + box.height + reach) + 1)
    x0, y0 = max(0, int(box.x) - left), max(0, int(box.y) - top)
    x1, y1 = int(box.x + box.width) - left + 1, int(box.y + box.height) - top + 1
    if right - left < 3 or bottom - top < 3:
        return None
    view = cv2.medianBlur(pixels[top:bottom, left:right].copy(), 3)
    inside = view[y0:y1, x0:x1]
    paper = np.bincount(inside[inside >= DARKEST_PAPER], minlength=256)
    if paper.sum() < 0.25 * inside.size:
        return None
    level = int(np.convolve(paper, np.ones(9), mode="same").argmax())
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.uint8(np.abs(view.astype(np.int16) - level) <= PAPER_TOLERANCE), connectivity=4)
    counts = np.bincount(labels[y0:y1, x0:x1].ravel())
    counts[0] = 0
    label = int(counts.argmax())
    if not counts[label]:
        return None
    x, y, width, height, area = map(int, stats[label])
    if cut_tails:
        body = _without_tails(np.uint8(labels == label), region, letter, left, top)
        if not body.any():
            return None
        labels, label = body, 1
        x, y, width, height = cv2.boundingRect(body)
        area = int(np.count_nonzero(body))
    # Paper that runs out of the search area is a panel or the page.
    if ((x == 0 and left > 0) or (y == 0 and top > 0)
            or (x + width == right - left and right < pixels.shape[1])
            or (y + height == bottom - top and bottom < pixels.shape[0])
            or area < 0.45 * width * height
            or width < 0.7 * box.width or height < 0.7 * box.height):
        return None
    component = np.uint8(labels[y:y + height, x:x + width] == label)
    # The blur above removes the dots of screentone. Around a caption that is its
    # paper, but a wider area is the background of a drawing.
    if area <= TONED_CAPTION * box.width * box.height:
        return component, left + x, top + y
    sharp = pixels[top + y:top + y + height, left + x:left + x + width].astype(np.int16)
    if is_screentone(np.uint8((component > 0) & (np.abs(sharp - level) <= PAPER_TOLERANCE)), component):
        return None
    return component, left + x, top + y


def _lines_point_at(room: np.ndarray, view: np.ndarray, letter: float) -> bool:
    """Whether separate lines run towards the room all around it."""
    away = cv2.distanceTransform(np.uint8(room == 0), cv2.DIST_L2, 5)
    contours, _ = cv2.findContours(np.uint8(away <= BESIDE_LINES * letter), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = max(contours, key=len)[:, 0].astype(int)
    ink = view[points[:, 1], points[:, 0]] < SHOUT_LINE_INK
    if np.count_nonzero(ink & ~np.roll(ink, 1)) < SHOUT_LINES:
        return False
    # Lines on at least three quarters of the way around, seen from the middle.
    ys, xs = np.nonzero(room)
    middle = np.array([xs.mean(), ys.mean()])
    outwards = points[ink] - middle
    directions = np.unique(np.int32(np.floor((np.arctan2(outwards[:, 1], outwards[:, 0]) / np.pi + 1) * 6)) % 12)
    if len(directions) < 9:
        return False
    smooth = cv2.GaussianBlur(view, (0, 0), 1)
    slope = np.stack([cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)], axis=-1)
    slope = slope[points[ink][:, 1], points[ink][:, 0]]
    steep = np.hypot(*slope.T) * np.hypot(*outwards.T)
    across = np.abs((slope * outwards).sum(axis=1)) / np.maximum(steep, 1e-6)
    return float(np.median(across)) <= AWAY_FROM_MIDDLE


def _find_shout(region: OCRRegion, letter: float, pixels: np.ndarray) -> tuple[np.ndarray, int, int] | None:
    """White room around the text that lines point at from all sides."""
    box, reach = region.box, letter * SHOUT_LETTERS
    left, top = max(0, int(box.x - reach)), max(0, int(box.y - reach))
    right = min(pixels.shape[1], int(box.x + box.width + reach))
    bottom = min(pixels.shape[0], int(box.y + box.height + reach))
    x0, y0 = max(0, int(box.x) - left), max(0, int(box.y) - top)
    x1, y1 = int(box.x + box.width) - left + 1, int(box.y + box.height) - top + 1
    view = pixels[top:bottom, left:right]
    paper = np.uint8(view >= SHOUT_PAPER)
    if not paper[y0:y1, x0:x1].size or paper[y0:y1, x0:x1].mean() < SMALLEST_PAPER:
        return None
    around = np.zeros_like(paper)
    margin = max(3, int(letter * 0.3))
    around[max(0, y0 - margin):y1 + margin, max(0, x0 - margin):x1 + margin] = 1
    around[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2] = 0
    if not around.any() or paper[around > 0].mean() < CLEAN_AROUND:
        return None
    # The letters themselves are no obstacle.
    paper[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2] = 1
    depth = cv2.distanceTransform(paper, cv2.DIST_L2, 5)
    height, width = paper.shape
    for gap in GAPS:
        near = gap * letter
        _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(depth > near), connectivity=8)
        counts = np.bincount(labels[y0:y1, x0:x1].ravel())
        counts[0] = 0
        label = int(counts.argmax())
        if not counts[label]:
            return None
        x, y, columns, rows, _ = map(int, stats[label])
        # The edge of the picture may cut a shout off; beyond the search area is open.
        if ((left > 0 and x <= near + 1) or (top > 0 and y <= near + 1)
                or (right < pixels.shape[1] and x + columns >= width - near - 1)
                or (bottom < pixels.shape[0] and y + rows >= height - near - 1)):
            continue
        room = np.uint8(cv2.distanceTransform(np.uint8(labels != label), cv2.DIST_L2, 5) <= near) & paper
        if not _lines_point_at(room, view, letter):
            continue
        ys, xs = np.nonzero(room)
        first, last, start, end = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        room = room[first:last, start:end]
        outline, _ = cv2.findContours(room, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.contourArea(cv2.convexHull(np.concatenate(outline)))
        if room.sum() < SHOUT_ROUND * hull or room.sum() < SHOUT_ROOM * box.width * box.height:
            continue
        return room, left + int(start), top + int(first)
    return None


# White glow ends this close to its letters, in letters, nearly all around them,
# and has their shape. Balloons that are this tight are round or square.
GLOW = 0.5
GLOW_EDGE = 90
GLOW_SOLID = 0.95


def _is_glow(component: np.ndarray, letter: float) -> bool:
    whole = filled(component)
    outline, _ = cv2.findContours(whole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = np.concatenate(outline)
    if np.count_nonzero(whole) >= GLOW_SOLID * cv2.contourArea(cv2.convexHull(points)):
        return False
    letters = (whole > 0) & (np.pad(component, 1) == 0)
    if not letters.any():
        return False
    away = cv2.distanceTransform(np.uint8(~letters), cv2.DIST_L2, 5)
    return float(np.percentile(away[points[:, 0, 1], points[:, 0, 0]], GLOW_EDGE)) <= GLOW * letter


# White panels have an outline as balloons do, but artwork beside their texts. A
# piece of it is larger than this in both directions, or there is this much ink
# further away than a missed column would be, all in letters. On 40 pages what
# was left in 227 balloons had at most 0.48 and 0.31.
ARTWORK, FAR_INK, FAR = 1.5, 1.0, 3.0
ARTWORK_INK = 150


# Blank paper beside a drawing is this many times as long as wide, and for more than this many widths
# without a text. On 40 pages the balloons of such a shape were empty for at most 0.4 widths.
SLENDER = 5
EMPTY = 1.2


def _is_strip(component: np.ndarray, left: int, top: int, texts: list[OCRRegion]) -> bool:
    """Whether paper is a long gap between drawings that a text happens to stand in.

    Without the texts of the page, as on English ones, nothing can be told.
    """
    height, width = component.shape
    long, wide = max(height, width), min(height, width)
    if not texts or long < SLENDER * wide:
        return False
    used = np.zeros(long + 2, dtype=bool)
    used[0] = used[-1] = True
    for text in texts:
        box = text.box
        if box.x > left + width or box.y > top + height or box.x + box.width < left or box.y + box.height < top:
            continue
        start, length = (box.y - top, box.height) if height >= width else (box.x - left, box.width)
        used[max(0, int(start)) + 1:max(0, int(start + length)) + 2] = True
    return np.diff(np.flatnonzero(used)).max() - 1 > EMPTY * wide


def is_panel(component: np.ndarray, left: int, top: int, classifier: OverlayBackgroundClassifier) -> bool:
    """Whether this paper has drawings on it, so that it is a panel and not a balloon.

    Without the texts of the page nothing can be told apart from them.
    """
    if not classifier.texts:
        return False
    height, width = component.shape
    key = (left, top, height, width, int(np.count_nonzero(component)))
    if key not in classifier.panels:
        classifier.panels[key] = _has_artwork(component, left, top, classifier)
    return classifier.panels[key]


def _has_artwork(component: np.ndarray, left: int, top: int, classifier: OverlayBackgroundClassifier) -> bool:
    height, width = component.shape
    known, sizes = np.zeros(component.shape, dtype=np.uint8), []
    for text in classifier.texts:
        box, letter = text.box, letter_size(text)
        if box.x > left + width or box.y > top + height or box.x + box.width < left or box.y + box.height < top:
            continue
        sizes.append(letter)
        for xs, ys in [((box.x, box.x + box.width), (box.y, box.y + box.height)),
                       *(tuple(zip(*polygon)) for polygon in text.annotation_polygons)]:
            around = letter * 0.3
            known[max(0, int(min(ys) - top - around)):max(0, int(max(ys) - top + around) + 1),
                  max(0, int(min(xs) - left - around)):max(0, int(max(xs) - left + around) + 1)] = 1
    if not sizes:
        return False
    letter = float(np.median(sizes))
    # The outline of a balloon and its soft edge belong to neither.
    inside = cv2.erode(filled(component), np.ones((5, 5), np.uint8))[1:-1, 1:-1]
    ink = np.uint8((classifier.pixels[top:top + height, left:left + width] < ARTWORK_INK) & (inside > 0) & (known == 0))
    if not ink.any():
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if stats[1:, 2:4].min(axis=1).max() > ARTWORK * letter:
        return True
    away = cv2.distanceTransform(1 - known, cv2.DIST_L2, 5)
    return np.count_nonzero(ink[away > FAR * letter]) > FAR_INK * letter ** 2


def balloon_area(
    region: OCRRegion, component_id: int | None, classifier: OverlayBackgroundClassifier,
) -> tuple[np.ndarray, int, int] | None:
    """The paper of the balloon around a text and where it starts, or None."""
    small = small_balloon(region, classifier)
    if small is not None:
        return small
    found = _paper_around(region, component_id, classifier)
    if found is None or _is_glow(found[0], letter_size(region)) or is_panel(*found, classifier):
        return None
    return _beside_text(*found, region, classifier.texts) if _is_strip(*found, classifier.texts) else found


def _beside_text(
    paper: np.ndarray, left: int, top: int, region: OCRRegion, texts: list[OCRRegion],
) -> tuple[np.ndarray, int, int]:
    """The part of a long gap that is level with the text. Elsewhere there may be artwork."""
    down = paper.shape[0] >= paper.shape[1]

    def reach(text: OCRRegion) -> tuple[float, float]:
        box, letter = text.box, letter_size(text)
        first, length = (box.y - top, box.height) if down else (box.x - left, box.width)
        return first - letter, first + length + letter

    start, end = reach(region)
    height, width = paper.shape
    others = [reach(text) for text in texts if text.box.x < left + width and text.box.x + text.box.width > left
              and text.box.y < top + height and text.box.y + text.box.height > top]
    # The cut runs through no other text.
    for first, last in sorted(others):
        if first < end and last > end:
            end = last
    for first, last in sorted(others, key=lambda other: -other[1]):
        if last > start and first < start:
            start = first
    start, end = max(0, int(start)), max(0, int(end) + 1)
    frame = slice(start, end) if down else (slice(None), slice(start, end))
    part, whole = paper[frame].copy(), filled(paper)[1:-1, 1:-1][frame]
    # A letter on the cut is a hole of the paper, which must stay closed.
    for edge in (0, -1):
        side = edge if down else (slice(None), edge)
        part[side] |= whole[side]
    return (part, left, top + start) if down else (part, left + start, top)


def glow_area(
    region: OCRRegion, component_id: int | None, classifier: OverlayBackgroundClassifier,
) -> tuple[np.ndarray, int, int] | None:
    """The white glow that sets a text off from the artwork, or None."""
    if small_balloon(region, classifier) is not None:
        return None
    found = _paper_around(region, component_id, classifier)
    return found if found is not None and _is_glow(found[0], letter_size(region)) else None


def _paper_around(
    region: OCRRegion, component_id: int | None, classifier: OverlayBackgroundClassifier,
) -> tuple[np.ndarray, int, int] | None:
    letter = letter_size(region)
    box = region.box
    if component_id is not None:
        key = (component_id, box.x, box.y, box.width, box.height, letter)
        if key not in classifier.papers:
            found = _known_balloon(component_id, classifier)
            classifier.papers[key] = _without_leaks(*found, region, letter, classifier) or found
        return classifier.papers[key]
    key = (box.x, box.y, box.width, box.height, letter, repr(region.source_polygons) if classifier.cut_tails else "")
    if key not in classifier.papers:
        found = _find_balloon(region, letter, classifier.pixels)
        if found is None and classifier.cut_tails:
            found = _find_balloon(region, letter, classifier.pixels, cut_tails=True)
        found = found or _find_shout(region, letter, classifier.pixels)
        if found is not None:
            found[0].flags.writeable = False
        classifier.papers[key] = found
    return classifier.papers[key]


def room_of_spiky_balloon(
    region: OCRRegion, component_id: int, classifier: OverlayBackgroundClassifier,
) -> tuple[np.ndarray, int, int] | None:
    """The room within an outline of short lines, whose paper alone also takes in the lines; or None."""
    component, left, top = _paper_around(region, component_id, classifier)
    return (component, left, top) if component.shape != tuple(classifier.stats[component_id][[3, 2]]) else None


def letter_size(region: OCRRegion) -> float:
    return region.letter_size or region.source_font_size or min(region.box.width, region.box.height)


def filled(component: np.ndarray) -> np.ndarray:
    """The component with its holes, such as the letters on it."""
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    interior = np.zeros((component.shape[0] + 2, component.shape[1] + 2), dtype=np.uint8)
    cv2.drawContours(interior, contours, -1, 1, cv2.FILLED, offset=(1, 1))
    return interior


def own_share(
    region: OCRRegion, others: list[OCRRegion], interior: np.ndarray, left: int, top: int, apart: float = 0,
) -> np.ndarray:
    """The part of a balloon that belongs to this text and to none of the others.

    ``interior`` is the balloon with its holes. ``apart`` keeps that distance
    between the parts of two texts.
    """
    height, width = interior.shape
    result = np.ones(interior.shape, dtype=bool)
    depth = None
    ys, xs = np.ogrid[0:height, 0:width]
    xs, ys = xs + left + 0.5, ys + top + 0.5
    for other in others:
        box = other.box
        if other.id == region.id or box.x > left + width or box.y > top + height or box.x + box.width < left or box.y + box.height < top:
            continue
        if depth is None:
            depth = cv2.distanceTransform(np.pad(interior, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        sides = (_neck_sides(depth, region.box, box, left, top)
                 or _joint_sides(interior, depth, region, other, left, top))
        own, theirs = sides if sides else (_box_distance(region.box, xs, ys), _box_distance(box, xs, ys))
        result &= own + apart < theirs
    return result


def balloon_shape(
    region: OCRRegion, component_id: int | None, classifier: OverlayBackgroundClassifier, others: list[OCRRegion],
    caption: tuple[np.ndarray, int, int] | None = None,
) -> LayoutShape | None:
    """Room for a translation in the region's own balloon or caption, or None.

    The balloon is cut into strips, each with the free span around the text. A
    balloon shared by several texts is divided between them, so translations
    can never overlap one another or leave the balloon.
    """
    font = letter_size(region)
    found = caption or balloon_area(region, component_id, classifier)
    if found is None:
        return None
    component, left, top = found
    height, width = component.shape
    interior = filled(component)
    depth = cv2.distanceTransform(interior, cv2.DIST_L2, 5)[1:-1, 1:-1]
    interior = interior[1:-1, 1:-1].copy()
    # Keep clear of the outline by a fraction of a character.
    allowed = depth > max(2.0, min(font * 0.2, min(width, height) * 0.05))
    # Half a character stays free between two texts.
    allowed &= own_share(region, others, interior, left, top, font * 0.5)

    step = max(1, int(np.ceil(height / MAXIMUM_ROWS)))
    rows = height // step
    strips = allowed[:rows * step].reshape(rows, step, width).all(axis=1)
    return _spans(strips, step, left, top, region.box)


def _spans(strips: np.ndarray, step: int, left: int, top: int, box: Box) -> LayoutShape | None:
    """Follow one free span up and down, starting next to the original text."""
    filled = np.flatnonzero(strips.any(axis=1))
    if not len(filled):
        return None
    middle = (box.y + box.height / 2 - top) / step - 0.5
    start = int(filled[np.abs(filled - middle).argmin()])
    # Every strip's spans, as [first, last) columns.
    edges = np.diff(np.pad(strips, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    spans = [np.stack([np.flatnonzero(row == 1), np.flatnonzero(row == -1)], axis=1) for row in edges]
    column = box.x + box.width / 2 - left
    first = spans[start]
    chosen = {start: first[np.maximum(np.maximum(first[:, 0] - column, column - first[:, 1]), 0).argmin()]}
    for direction in (-1, 1):
        row = start + direction
        while 0 <= row < len(spans) and len(spans[row]):
            previous = chosen[row - direction]
            common = np.minimum(spans[row][:, 1], previous[1]) - np.maximum(spans[row][:, 0], previous[0])
            if common.max() <= 0:
                break
            chosen[row] = spans[row][common.argmax()]
            row += direction
    order = sorted(chosen)
    return LayoutShape(
        y=top + order[0] * step, row_height=step,
        spans=[(left + int(chosen[row][0]), left + int(chosen[row][1])) for row in order],
    )
