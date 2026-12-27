"""How large the original lettering is, which the size of its box does not tell.

A box includes padding and often furigana, so it is up to two and a half times
as wide as a letter. Balloons lettered alike must look alike.
"""
from __future__ import annotations

import re
from statistics import median

import numpy as np

from app.models.schemas import OCRRegion

INK = 110
# Boxes are drawn about this many letters longer than the text they hold.
BOX_PADDING = 0.5
# Kana and kanji fill most of their square; this is the widest column's share.
INK_SHARE = 0.92
# Usual ratio between the width of a column's box and its letters.
BOX_SHARE = 1.45
# Sizes closer than this are the same lettering, measured inexactly.
SAME_SIZE = 1.18
# Ruby is at most this large beside the letters it explains.
RUBY_SIZE = 0.75
_RUBY = re.compile(r"[ぁ-んァ-ンー]{1,6}")


def units(text: str) -> float:
    return sum(0.5 if character in "!?" else 1.0 for character in re.sub(r"\s", "", text))


def _main_run(ink: np.ndarray) -> int:
    """Width of the run of columns with the most ink: the letters, not the ruby."""
    edges = np.flatnonzero(np.diff(np.pad(ink.any(axis=0).astype(np.int8), 1)))
    return max(((int(ink[:, a:b].sum()), int(b - a)) for a, b in zip(edges[::2], edges[1::2])), default=(0, 0))[1]


def _measure(region: OCRRegion, pixels: np.ndarray) -> float | None:
    vertical = region.orientation == "vertical"
    if not vertical:
        pixels = pixels.T
    columns = []
    for polygon in region.source_polygons:
        xs, ys = [point[0] for point in polygon], [point[1] for point in polygon]
        across, along = (xs, ys) if vertical else (ys, xs)
        columns.append((min(across), min(along), max(across), max(along)))
    length = units(region.source_text)
    if not columns or not length:
        return None
    widest = max(right - left for left, _, right, _ in columns)
    # Narrow columns are ruby found on its own.
    columns = [column for column in columns if column[2] - column[0] > 0.6 * widest]
    pitch = sum(bottom - top for _, top, _, bottom in columns) / (length + BOX_PADDING * len(columns))
    box = median(right - left for left, _, right, _ in columns) / BOX_SHARE
    ink = max(_main_run(
        pixels[max(0, int(top)):int(bottom) + 1, max(0, int(left)):int(right) + 1] < INK,
    ) for left, top, right, bottom in columns) / INK_SHARE
    return float(median([pitch, box, ink]))


def with_letter_sizes(regions: list[OCRRegion], pixels: np.ndarray) -> list[OCRRegion]:
    """Add the size of the letters, equal where the page uses one size."""
    sizes = {index: size for index, region in enumerate(regions) if (size := _measure(region, pixels))}
    order = sorted(sizes, key=sizes.get)
    while order:
        # The size that most of the remaining regions share.
        groups = [[i for i in order if sizes[center] / SAME_SIZE <= sizes[i] <= sizes[center] * SAME_SIZE] for center in order]
        group = max(groups, key=len)
        shared = median(sizes[i] for i in group)
        for i in group:
            sizes[i] = shared
        order = [i for i in order if i not in group]
    return [region.model_copy(update={"letter_size": round(sizes[index], 2) if index in sizes else None})
            for index, region in enumerate(regions)]


def absorb_ruby_pieces(regions: list[OCRRegion]) -> list[OCRRegion]:
    """Give ruby that was taken for dialogue of its own back to the text it belongs to.

    Its ink still has to disappear with that text, so its outline is kept there.
    """
    owners: dict[int, int] = {}
    for index, piece in enumerate(regions):
        if not piece.letter_size or not _RUBY.fullmatch(piece.source_text):
            continue
        box = piece.box
        for other, base in enumerate(regions):
            if other == index or not base.letter_size or piece.letter_size > RUBY_SIZE * base.letter_size:
                continue
            width = min(box.x + box.width, base.box.x + base.box.width) - max(box.x, base.box.x)
            height = min(box.y + box.height, base.box.y + base.box.height) - max(box.y, base.box.y)
            if width > 0 and height > 0 and width * height >= 0.3 * box.width * box.height:
                owners[index] = other
                break
    outlines: dict[int, list] = {}
    for index, owner in owners.items():
        outlines.setdefault(owner, []).extend([*regions[index].source_polygons, *regions[index].annotation_polygons])
    return [region.model_copy(update={"annotation_polygons": [*region.annotation_polygons, *outlines[index]]})
            if index in outlines else region for index, region in enumerate(regions) if index not in owners]
