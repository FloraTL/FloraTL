"""Text in light letters on a black panel.

A tall page is made smaller before the detectors see it. Dark letters on paper
survive that, but of light letters on black only a part of a column is found, and
what is cut is read and translated as if it were all. So a black panel that holds
text is looked at once more by itself, enlarged.
"""
from __future__ import annotations

import numpy as np

Bounds = tuple[float, float, float, float]
# Printed black, also after JPEG; the darkest screentone is lighter on average.
BLACK = 48
# The letters with their soft edges.
LIGHT = 110
# How much of the edge around a text must be black, and how thick that edge is. In a
# panel that is known, ruby, the next column or a drawing may touch the text.
BLACK_EDGE, EDGE_IN_PANEL, EDGE = 0.7, 0.35, 3
# A panel, not hair or a shadow: its shorter side and the black part of it.
SHORTEST_PANEL, BLACK_PART = 90, 0.3
MOST_PANELS = 4
# How wide a dash or a dot is, and how far apart they are, against the letters.
TAIL_WIDTH, TAIL_GAP = 0.45, 0.6
# A column with its outlines against the height of one letter.
LETTER_ROOM = 1.5


def is_on_black(pixels: np.ndarray, bounds: Bounds, edge: float = BLACK_EDGE) -> bool:
    """Whether a text is light and has black around it."""
    height, width = pixels.shape
    x1, y1 = max(0, int(bounds[0])), max(0, int(bounds[1]))
    x2, y2 = min(width, int(np.ceil(bounds[2]))), min(height, int(np.ceil(bounds[3])))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return False
    inside = pixels[y1:y2, x1:x2]
    if not 0.05 <= float((inside >= 200).mean()) <= 0.75:
        return False
    left, top, right, bottom = max(0, x1 - EDGE), max(0, y1 - EDGE), min(width, x2 + EDGE), min(height, y2 + EDGE)
    around = np.concatenate([part.ravel() for part in (
        pixels[top:y1, left:right], pixels[y2:bottom, left:right], pixels[y1:y2, left:x1], pixels[y1:y2, x2:right])])
    return bool(around.size) and float((around <= BLACK).mean()) >= edge


def fitted(pixels: np.ndarray, bounds: Bounds) -> Bounds:
    """``bounds`` without the black around the letters, but for one pixel.

    The detector leaves more room around ruby than around a column, for its size.
    """
    x1, y1 = max(0, int(bounds[0])), max(0, int(bounds[1]))
    light = pixels[y1:int(np.ceil(bounds[3])), x1:int(np.ceil(bounds[2]))] >= LIGHT
    columns, rows = np.flatnonzero(light.any(axis=0)), np.flatnonzero(light.any(axis=1))
    if not len(columns):
        return bounds
    return (max(bounds[0], float(x1 + columns[0] - 1)), max(bounds[1], float(y1 + rows[0] - 1)),
            min(bounds[2], float(x1 + columns[-1] + 2)), min(bounds[3], float(y1 + rows[-1] + 2)))


def tail(pixels: np.ndarray, bounds: Bounds, letters: int = 0) -> Bounds | None:
    """The dash and the dots below a column of light letters, which no detector takes for text.

    Only as wide as they are: what is drawn beside them is not erased with them.
    ``letters`` is how many the column has. Its box may hold the ruby as well, which
    makes it wider than a letter and moves its middle.
    """
    x1, x2, top = max(0, int(bounds[0])), int(np.ceil(bounds[2])), int(np.ceil(bounds[3]))
    letter = float(x2 - x1)
    middle = letter / 2
    if letters and (high := (top - bounds[1]) / letters * LETTER_ROOM) < letter:
        letter = high
        weight = (pixels[max(0, int(bounds[1])):top, x1:x2] >= LIGHT).sum(axis=0).cumsum()
        middle = float(np.searchsorted(weight, weight[-1] / 2)) if weight[-1] else middle
    strip = pixels[top:top + round(8 * letter), x1:x2] >= LIGHT
    reach = letter * TAIL_WIDTH / 2
    end = empty = 0
    left, right = x2 - x1, 0
    for row, light in enumerate(strip):
        # Only what crosses the middle counts, a drawing may begin beside it.
        places = np.flatnonzero(light)
        runs = np.split(places, np.flatnonzero(np.diff(places) > 1) + 1)
        # A dark dash shows as the two light edges beside it.
        across = [run for run in runs if len(run) and run[0] <= middle + reach and run[-1] >= middle - reach]
        if not across:
            empty += 1
            if empty > letter * TAIL_GAP:
                break
        elif across[-1][-1] - across[0][0] + 1 > letter * TAIL_WIDTH:
            break
        else:
            end, empty = row + 1, 0
            left, right = min(left, int(across[0][0])), max(right, int(across[-1][-1]) + 1)
    return (float(x1 + left), float(top), float(x1 + right), float(top + end)) if end >= letter * TAIL_WIDTH else None


def black_panels(pixels: np.ndarray, texts: list[Bounds]) -> list[tuple[int, int, int, int]]:
    """The black panels that hold one of ``texts``, the largest first."""
    import cv2

    texts = [text for text in texts if is_on_black(pixels, text)]
    if not texts:
        return []
    count, labels, stats, _ = cv2.connectedComponentsWithStats((pixels <= BLACK).astype(np.uint8), connectivity=4)
    found = {}
    for x1, y1, x2, y2 in texts:
        area = labels[max(0, int(y1) - EDGE):int(np.ceil(y2)) + EDGE, max(0, int(x1) - EDGE):int(np.ceil(x2)) + EDGE]
        names, sizes = np.unique(area[area > 0], return_counts=True)
        if not len(names):
            continue
        name = int(names[int(np.argmax(sizes))])
        left, top, width, height, black = (int(value) for value in stats[name])
        if min(width, height) >= SHORTEST_PANEL and black >= width * height * BLACK_PART:
            found[name] = (left, top, left + width, top + height)
    panels: list[tuple[int, int, int, int]] = []
    for panel in sorted(found.values(), key=lambda p: (p[2] - p[0]) * (p[3] - p[1]), reverse=True):
        if not any(o[0] <= panel[0] and o[1] <= panel[1] and o[2] >= panel[2] and o[3] >= panel[3] for o in panels):
            panels.append(panel)
    return panels[:MOST_PANELS]
