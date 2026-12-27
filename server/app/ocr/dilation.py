"""Grow a mask by a round brush, as ``cv2.dilate`` does, in a fraction of its time.

OpenCV tries every pixel of the brush at every pixel of the picture. For large
lettering that is a brush of 25,000 pixels and most of the time of a page.
"""
from __future__ import annotations

import cv2
import numpy as np


# Up to this radius OpenCV itself is faster.
SMALL = 16


def round_kernel(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))


def dilated(mask: np.ndarray, radius: int) -> np.ndarray:
    """Exactly ``cv2.dilate(mask, round_kernel(radius))`` for a mask of 0 and 255."""
    result = np.zeros_like(mask)
    left, top, width, height = cv2.boundingRect(mask)
    if not width:
        return result
    window = (slice(max(0, top - radius), top + height + radius), slice(max(0, left - radius), left + width + radius))
    if radius <= SMALL:
        result[window] = cv2.dilate(mask[window], round_kernel(radius))
        return result
    ink = np.pad(mask[window], ((radius, radius), (0, 0)))
    away = cv2.distanceTransform(np.uint8(ink == 0), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[radius:-radius]
    # OpenCV rounds the width of each row of its brush, so its edge is up to half
    # a pixel off the circle. Only pixels that near the edge need a closer look.
    grown = np.uint8(away < radius - 0.6) * 255
    ys, xs = np.nonzero((away >= radius - 0.6) & (away <= radius + 0.6))
    if len(ys):
        columns = np.arange(ink.shape[1], dtype=np.int32)
        before = np.maximum.accumulate(np.where(ink > 0, columns, -2 * radius), axis=1)
        after = np.minimum.accumulate(np.where(ink > 0, columns, len(columns) + 2 * radius)[:, ::-1], axis=1)[:, ::-1]
        reached = np.zeros(len(ys), dtype=bool)
        for row, reach in enumerate((round_kernel(radius).sum(axis=1).astype(np.int32) - 1) // 2):
            reached |= (xs - before[ys + row, xs] <= reach) | (after[ys + row, xs] - xs <= reach)
        grown[ys[reached], xs[reached]] = 255
    result[window] = grown
    return result
