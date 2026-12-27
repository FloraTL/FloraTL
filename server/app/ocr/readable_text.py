"""Keep a translation readable on whatever is behind it.

The lettering of a comic takes its colour from the paper it stands on. On
artwork that paper is gone, so the colour is checked against the restored
picture and gets an outline where parts of the picture would swallow it.
"""
from __future__ import annotations

import cv2
import numpy as np

# Contrast as WCAG 2 measures it: body text needs 4.5, large text 3.
READABLE = 4.5
VISIBLE = 3.0
# A translation is outlined when more than this share of the picture hides it.
HIDDEN = 0.03
DARK, LIGHT = np.array([17, 24, 39], dtype=np.uint8), np.array([255, 255, 255], dtype=np.uint8)
# Below this difference between its channels a colour is a shade of grey.
GREY = 40
# How far a caption's shaded paper may be from its usual tone, and how much of
# the text's box and of its own hull it covers at least.
SHADED = 90
CAPTION_PAPER = 0.4
CAPTION_COVER = 0.9
CAPTION_SOLID = 0.94


def luminance(colors: np.ndarray) -> np.ndarray:
    value = np.asarray(colors, dtype=np.float64) / 255
    return np.where(value <= 0.03928, value / 12.92, ((value + 0.055) / 1.055) ** 2.4) @ [0.2126, 0.7152, 0.0722]


def contrast(ground: np.ndarray, color: np.ndarray) -> np.ndarray:
    behind, ink = luminance(ground), float(luminance(color))
    return (np.maximum(behind, ink) + 0.05) / (np.minimum(behind, ink) + 0.05)


def readable_color(color: np.ndarray, ground: np.ndarray, least: float) -> np.ndarray:
    """The colour itself, or the closest one that can be read on most of the ground."""
    if not len(ground) or np.median(contrast(ground, color)) >= least:
        return color
    ink = max((DARK, LIGHT), key=lambda ink: float(np.median(contrast(ground, ink))))
    if int(color.max()) - int(color.min()) >= GREY:
        for share in (0.25, 0.5, 0.75):
            mixed = np.rint(color + (ink.astype(np.float64) - color) * share).astype(np.uint8)
            if np.median(contrast(ground, mixed)) >= least:
                return mixed
    return ink


def outline_for(color: np.ndarray, ground: np.ndarray) -> np.ndarray | None:
    """A colour around the letters where the ground hides some of them."""
    if not len(ground) or np.mean(contrast(ground, color) < VISIBLE) <= HIDDEN:
        return None
    return max((DARK, LIGHT), key=lambda edge: float(contrast(edge[None], color)[0]))


def caption_paper(pixels: np.ndarray, core: np.ndarray, tone: np.ndarray) -> np.ndarray | None:
    """The inside of a box of this tone around the text, which has to stay.

    Such a box may be shaded towards its edge, so that no even paper is found.
    White glow has the shape of its letters and never fills its hull.
    """
    near = np.uint8(np.abs(pixels.astype(np.int16) - tone).max(axis=2) <= SHADED)
    if near[core > 0].mean() < CAPTION_PAPER:
        return None
    count, labels = cv2.connectedComponents(near, connectivity=4)
    overlaps = np.bincount(labels[core > 0], minlength=count)
    overlaps[0] = 0
    label = int(overlaps.argmax())
    if not overlaps[label]:
        return None
    contours, _ = cv2.findContours(np.uint8(labels == label), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    inside = np.zeros_like(near)
    cv2.drawContours(inside, contours, -1, 1, cv2.FILLED)
    # A light post behind the box can run on from it.
    rows, columns = np.nonzero(core)
    thin = 2 * (min(np.ptp(rows), np.ptp(columns)) // 2) + 1
    inside = cv2.morphologyEx(inside, cv2.MORPH_OPEN, np.ones((thin, thin), np.uint8))
    contours, _ = cv2.findContours(inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or inside[[0, -1]].any() or inside[:, [0, -1]].any():
        return None
    hull = cv2.contourArea(cv2.convexHull(np.concatenate(contours)))
    if inside[core > 0].mean() < CAPTION_COVER or np.count_nonzero(inside) < CAPTION_SOLID * hull:
        return None
    return inside
