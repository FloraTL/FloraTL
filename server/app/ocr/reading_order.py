"""Put the balloons of a page in the order a reader meets them.

Balloons are translated, and appear, in this order, and each one gives the next
its context. Japanese comics start at the top right, webtoons and Korean ones at
the top left, so the reader chooses the direction.
"""
from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from app.models.schemas import Box, OCRRegion

ReadingDirection = Literal["ltr", "rtl"]
_PAGE_HEIGHT = 1200
_LIGHT, _DARK = 225, 40
# Checked by eye on 16 of the test pages: a stricter share misses gutters that a
# balloon or a stroke crosses, a looser one cuts through white panels.
_GUTTER_SHARE = 0.96
_GUTTER_WIDTH = 4 / 1200
_MAX_DEPTH = 6

Rect = tuple[int, int, int, int]


def _cuts(blank: np.ndarray, minimum_gap: int, minimum_part: int) -> list[tuple[int, int]]:
    """Split a line of blank flags into the parts between wide enough gaps."""
    parts: list[tuple[int, int]] = []
    start: int | None = None
    gap = 0
    for index, empty in enumerate(blank):
        if not empty:
            if start is None:
                start = index
            gap = 0
        elif start is not None:
            gap += 1
            if gap == minimum_gap:
                parts.append((start, index - gap + 1))
                start = None
    if start is not None:
        parts.append((start, len(blank) - gap))
    # A page number or a stray line is not a row of panels of its own.
    return [part for part in parts if part[1] - part[0] >= minimum_part]


def _panels(gray: np.ndarray, rect: Rect, right_first: bool, depth: int = 0) -> list[Rect]:
    """Cut along gutters: rows from the top, then panels of a row by direction."""
    left, top, right, bottom = rect
    area = gray[top:bottom, left:right]
    if depth < _MAX_DEPTH and min(area.shape) >= 40:
        light, dark = area >= _LIGHT, area <= _DARK
        for axis in (1, 0):
            blank = np.maximum(light.mean(axis=axis), dark.mean(axis=axis)) >= _GUTTER_SHARE
            parts = _cuts(blank, max(3, round(gray.shape[0] * _GUTTER_WIDTH)), round(gray.shape[0] * 0.05))
            if len(parts) > 1:
                boxes = [(left, top + a, right, top + b) if axis else (left + a, top, left + b, bottom) for a, b in parts]
                if not axis and right_first:
                    boxes.reverse()
                return [panel for box in boxes for panel in _panels(gray, box, right_first, depth + 1)]
    return [rect]


def _within_panel(regions: list[OCRRegion], right_first: bool) -> list[OCRRegion]:
    """Balloons side by side form a row; rows follow each other downwards."""
    rows: list[list[OCRRegion]] = []
    for region in sorted(regions, key=lambda region: region.box.y):
        if rows:
            first = rows[-1][0].box
            shared = min(first.y + first.height, region.box.y + region.box.height) - region.box.y
            if shared >= 0.5 * min(first.height, region.box.height):
                rows[-1].append(region)
                continue
        rows.append([region])

    def across(region: OCRRegion) -> float:
        centre = region.box.x + region.box.width / 2
        return -centre if right_first else centre

    return [region for row in rows for region in sorted(row, key=across)]


def _halves(gray: np.ndarray) -> list[Rect]:
    """Two facing pages in one picture are read one after the other."""
    height, width = gray.shape
    whole = [(0, 0, width, height)]
    if width <= height * 1.15:
        return whole
    first, last = round(width * 0.46), round(width * 0.54)
    middle = gray[:, first:last]
    share = np.maximum((middle >= _LIGHT).mean(axis=0), (middle <= _DARK).mean(axis=0))
    if share.max() < _GUTTER_SHARE:
        return whole
    fold = first + int(share.argmax())
    return [(0, 0, fold, height), (fold, 0, width, height)]


def _in_picture(regions: list[OCRRegion], image: Image.Image, box: Rect, right_first: bool) -> list[OCRRegion]:
    if len(regions) < 2:
        return regions
    picture = image.crop(box).convert("L")
    scale = min(1.0, _PAGE_HEIGHT / picture.height)
    size = (max(1, round(picture.width * scale)), max(1, round(picture.height * scale)))
    gray = cv2.resize(np.asarray(picture), size, interpolation=cv2.INTER_AREA)
    halves = _halves(gray)
    if right_first:
        halves.reverse()
    panels = [panel for half in halves for panel in _panels(gray, half, right_first)]
    members = _nearest(regions, [
        (box[0] + a / scale, box[1] + b / scale, box[0] + c / scale, box[1] + d / scale) for a, b, c, d in panels
    ])
    return [region for panel in members for region in _within_panel(panel, right_first)]


def _nearest(regions: list[OCRRegion], boxes: Sequence[tuple[float, float, float, float]]) -> list[list[OCRRegion]]:
    members: list[list[OCRRegion]] = [[] for _ in boxes]
    for region in regions:
        x, y = region.box.x + region.box.width / 2, region.box.y + region.box.height / 2
        members[min(range(len(boxes)), key=lambda index: (
            max(boxes[index][0] - x, 0, x - boxes[index][2]) ** 2
            + max(boxes[index][1] - y, 0, y - boxes[index][3]) ** 2
        ))].append(region)
    return members


def in_reading_order(
    regions: list[OCRRegion], image: Image.Image, direction: ReadingDirection, pictures: Sequence[Box] = (),
) -> list[OCRRegion]:
    """``pictures`` are the separate pictures inside the image, first one first."""
    if len(regions) < 2:
        return regions
    boxes: list[Rect] = []
    for picture in pictures:
        if not all(map(math.isfinite, (picture.x, picture.y, picture.width, picture.height))):
            continue
        left, top = max(0, math.floor(picture.x)), max(0, math.floor(picture.y))
        right = min(image.width, math.ceil(picture.x + picture.width))
        bottom = min(image.height, math.ceil(picture.y + picture.height))
        if right > left and bottom > top:
            boxes.append((left, top, right, bottom))
    boxes = boxes or [(0, 0, image.width, image.height)]
    return [
        region for box, members in zip(boxes, _nearest(regions, boxes))
        for region in _in_picture(members, image, box, direction == "rtl")
    ]
