from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from app.models.schemas import Box, OCRRegion


OverlayBackgroundMode = Literal["white", "outline"]


@dataclass(frozen=True)
class OverlayBackgroundAnalysis:
    mode: OverlayBackgroundMode
    text_box: Box | None = None
    component_id: int | None = None

# Manga artwork is often almost entirely white, so brightness alone cannot
# distinguish a balloon from text printed directly over a drawing. Threshold
# the page once, then look for a bounded white connected component surrounding
# each OCR box. Balloon and narration interiors form moderately sized enclosed
# components; open panel backgrounds run into the image edge or are far larger
# than the detected text.
WHITE_PIXEL_THRESHOLD = 242
MINIMUM_LOCAL_WHITE_RATIO = 0.20
MINIMUM_LOCAL_MEAN_LUMA = 165.0
MINIMUM_COMPONENT_AREA_RATIO = 0.75
MAXIMUM_COMPONENT_AREA_RATIO = 12.0
MINIMUM_COMPONENT_OVERLAP_RATIO = 0.05
MINIMUM_COMPONENT_AXIS_COVERAGE = 0.70
# Screentone is white between its dots, so a toned background is connected and
# enclosed like a balloon. Its dots stand in a grid: on 40 pages at most 0.12 of
# the specks in a balloon did, and drawn tones of several sizes reached 0.57 or
# more. Letters covered at most 0.28 of a balloon, dense or blurred tones more.
SPECK = 12
FEWEST_SPECKS = 30
GRID = 0.4
MINIMUM_PAPER = 0.6


def _specks(dark: np.ndarray) -> np.ndarray:
    """Middles of the small dark spots."""
    _, _, stats, middles = cv2.connectedComponentsWithStats(np.uint8(dark), connectivity=8)
    return middles[1:][stats[1:, 2:4].max(axis=1) <= SPECK]


def _in_grid(specks: np.ndarray) -> bool:
    # The three nearest neighbours of a dot are equally far away, and as far as
    # those of every other dot. A sample keeps large backgrounds cheap.
    if len(specks) < FEWEST_SPECKS:
        return False
    sample = specks[::max(1, len(specks) // 300)]
    distances = np.hypot(*(sample[:, None] - specks[None]).transpose(2, 0, 1))
    nearest = np.sort(np.partition(distances, 3, axis=1)[:, :4], axis=1)[:, 1:]
    usual = np.median(nearest[:, 0])
    return float((np.abs(nearest - usual) <= 0.25 * usual).all(axis=1).mean()) >= GRID


def has_dots(dark: np.ndarray) -> bool:
    """Whether the dark pixels are mostly the dots of screentone."""
    return _in_grid(_specks(dark))


def is_screentone(paper: np.ndarray, area: np.ndarray | None = None) -> bool:
    """Whether paper is only the gaps between the dots of an area, by default all it encloses."""
    outline, _ = cv2.findContours(paper if area is None else area, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    whole = np.zeros_like(paper)
    cv2.drawContours(whole, outline, -1, 1, cv2.FILLED)
    specks = _specks((whole > 0) & (paper == 0))
    if len(specks) < FEWEST_SPECKS:
        return False
    return np.count_nonzero(paper) < MINIMUM_PAPER * np.count_nonzero(whole) or _in_grid(specks)


class OverlayBackgroundClassifier:
    def __init__(self, image: Image.Image, *, cut_tails: bool = False) -> None:
        # Coloured balloons of English comics are often chained by their tails.
        self.cut_tails = cut_tails
        grayscale = image if image.mode == "L" else image.convert("L")
        self.pixels = np.asarray(grayscale, dtype=np.uint8)
        mask = np.uint8(self.pixels >= WHITE_PIXEL_THRESHOLD)
        _, self.labels, self.stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        self._toned: dict[int, bool] = {}
        # The texts of a Japanese page, once they are known; see text_layout.is_panel.
        self.texts: list[OCRRegion] = []
        self.panels: dict[tuple[int, ...], bool] = {}
        # What was found around each text, which several steps ask for; see text_layout._paper_around.
        self.papers: dict[tuple, tuple[np.ndarray, int, int] | None] = {}

    def is_toned(self, label_id: int) -> bool:
        """Whether this white area is only the gaps between screentone dots."""
        if label_id not in self._toned:
            left, top, width, height, _ = (int(value) for value in self.stats[label_id])
            self._toned[label_id] = is_screentone(np.uint8(self.labels[top:top + height, left:left + width] == label_id))
        return self._toned[label_id]

    def analyze(self, box: Box) -> OverlayBackgroundAnalysis:
        height, width = self.pixels.shape
        if box.x >= width or box.y >= height or box.x + box.width <= 0 or box.y + box.height <= 0:
            return OverlayBackgroundAnalysis("outline")

        left = max(0, min(width - 1, int(box.x)))
        top = max(0, min(height - 1, int(box.y)))
        right = max(left + 1, min(width, int(box.x + box.width + 0.999)))
        bottom = max(top + 1, min(height, int(box.y + box.height + 0.999)))
        region = self.pixels[top:bottom, left:right]
        region_area = int(region.size)
        if not region_area:
            return OverlayBackgroundAnalysis("outline")

        white_ratio = float(np.count_nonzero(region >= WHITE_PIXEL_THRESHOLD)) / region_area
        mean_luma = float(region.mean())
        if white_ratio < MINIMUM_LOCAL_WHITE_RATIO or mean_luma < MINIMUM_LOCAL_MEAN_LUMA:
            return OverlayBackgroundAnalysis("outline")

        region_width = right - left
        region_height = bottom - top
        label_ids, overlaps = np.unique(self.labels[top:bottom, left:right], return_counts=True)
        candidates = sorted(
            (
                (int(overlap), int(label_id))
                for label_id, overlap in zip(label_ids, overlaps)
                if label_id != 0
            ),
            reverse=True,
        )
        for overlap, label_id in candidates:
            component_left, component_top, component_width, component_height, component_area = (
                int(value) for value in self.stats[label_id]
            )
            touches_image_edge = (
                component_left == 0
                or component_top == 0
                or component_left + component_width >= width
                or component_top + component_height >= height
            )
            if touches_image_edge:
                continue

            component_area_ratio = component_area / region_area
            overlap_ratio = overlap / region_area
            width_coverage = component_width / region_width
            height_coverage = component_height / region_height
            if (
                MINIMUM_COMPONENT_AREA_RATIO <= component_area_ratio <= MAXIMUM_COMPONENT_AREA_RATIO
                and overlap_ratio >= MINIMUM_COMPONENT_OVERLAP_RATIO
                and width_coverage >= MINIMUM_COMPONENT_AXIS_COVERAGE
                and height_coverage >= MINIMUM_COMPONENT_AXIS_COVERAGE
                and not self.is_toned(label_id)
            ):
                # The OCR box describes ink, not the usable balloon interior.
                # Return the bounded white component as a separate text layout
                # area.  The extension still covers only the much smaller OCR
                # box, so a roomy layout never turns into a large white card.
                layout_left = max(0.0, min(float(component_left), box.x))
                layout_top = max(0.0, min(float(component_top), box.y))
                layout_right = min(
                    float(width),
                    max(float(component_left + component_width), box.x + box.width),
                )
                layout_bottom = min(
                    float(height),
                    max(float(component_top + component_height), box.y + box.height),
                )
                return OverlayBackgroundAnalysis(
                    "white",
                    Box(
                        x=layout_left,
                        y=layout_top,
                        width=max(1.0, layout_right - layout_left),
                        height=max(1.0, layout_bottom - layout_top),
                    ),
                    component_id=label_id,
                )
        return OverlayBackgroundAnalysis("outline")

    def classify(self, box: Box) -> OverlayBackgroundMode:
        return self.analyze(box).mode


def classify_overlay_background(image: Image.Image, box: Box) -> OverlayBackgroundMode:
    return OverlayBackgroundClassifier(image).classify(box)
