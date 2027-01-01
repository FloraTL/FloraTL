from __future__ import annotations

import base64
from collections.abc import Callable
import logging
import math
import unicodedata
from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from app.models.schemas import BackgroundPatch, Box, ImageRegion, LayoutShape, OCRRegion, TranslationResult
from app.ocr.detector import source_polygons
from app.ocr.dark_panels import BLACK, EDGE_IN_PANEL, is_on_black
from app.ocr.dilation import dilated
from app.ocr.latin_lines import is_latin_page, writing_angle
from app.ocr.local_inpainting import LocalBackgroundInpainter, on_graphics_card
from app.ocr.overlay_background import (
    WHITE_PIXEL_THRESHOLD, OverlayBackgroundAnalysis, OverlayBackgroundClassifier, has_dots,
)
from app.ocr.balloon_paper import BalloonPaper, find_paper, letters_outside, lettering, rest_of_balloon, stroke_ends
from app.ocr.outlined_box import GLOW, is_shaded, outlined_box
from app.ocr.parallel import for_each, for_each_column, in_order
from app.ocr.readable_text import READABLE, SHADED, VISIBLE, caption_paper, outline_for, readable_color
from app.ocr.text_layout import balloon_shape, glow_area, is_known_panel, letter_size, room_of_spiky_balloon
from app.ocr.text_layout import filled as with_holes


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TextReplacement:
    background_patch: BackgroundPatch
    text_box: Box
    text_color: str
    text_outline: str | None = None


def _kernel(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))


def _dominant_color(pixels: np.ndarray) -> np.ndarray:
    # A mean picks up the original ink and produces gray boxes on white
    # balloons. Sample the most common color cluster instead.
    quantized = pixels.astype(np.uint16) // 16
    keys = quantized[:, 0] * 256 + quantized[:, 1] * 16 + quantized[:, 2]
    dominant = int(np.bincount(keys, minlength=4096).argmax())
    return np.median(pixels[keys == dominant], axis=0).astype(np.uint8)


# How much of a text's ink may stay because it touches artwork.
JOINED_TO_ARTWORK = 0.25
# A lone letter more often touches the outline of its small balloon.
SEVERAL_LETTERS = 1.5


def _region_background(region: OCRRegion, classifier: OverlayBackgroundClassifier) -> OverlayBackgroundAnalysis:
    analysis = _white_around(region, classifier)
    if analysis.component_id is not None and is_known_panel(analysis.component_id, region, classifier):
        return OverlayBackgroundAnalysis("outline")
    if analysis.component_id is not None and not is_latin_page(classifier.texts or [region]):
        left, top, right, bottom = _bounds_on(region, classifier.pixels.shape)
        frame = slice(top, bottom), slice(left, right)
        if _is_only_outline(region, classifier.labels[frame] == analysis.component_id, classifier.pixels[frame], left, top):
            return OverlayBackgroundAnalysis("outline")
    return analysis


def _bounds_on(region: OCRRegion, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    box = region.box
    return (max(0, int(box.x) - 4), max(0, int(box.y) - 4),
            min(shape[1], math.ceil(box.x + box.width) + 4), min(shape[0], math.ceil(box.y + box.height) + 4))


def _white_around(region: OCRRegion, classifier: OverlayBackgroundClassifier) -> OverlayBackgroundAnalysis:
    analysis = classifier.analyze(region.box)
    if analysis.component_id is not None:
        return analysis
    # Dense multi-column text can cover most of a balloon's white pixels.
    # Check the actual columns rather than rejecting the entire merged box.
    columns = []
    for polygon in source_polygons(region):
        points = np.asarray(polygon, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
            return analysis
        left, top = points.min(axis=0)
        right, bottom = points.max(axis=0)
        columns.append(classifier.analyze(Box(x=left, y=top, width=right - left, height=bottom - top)))
    if columns and columns[0].component_id is not None and all(item.component_id == columns[0].component_id for item in columns):
        return columns[0]
    return analysis


def _on_white_paper(pixels: np.ndarray, mask: np.ndarray, other_text: np.ndarray) -> bool:
    """Whether plain white is all that belongs behind these letters.

    Furigana between two columns is too small to find its balloon by itself,
    and its surroundings contain neighbouring glyphs. Redrawing takes seconds.
    """
    light = pixels.min(axis=2) >= 245
    inside = mask > 0
    around = (cv2.dilate(mask, _kernel(6)) > 0) & ~inside
    if not np.any(around) or light[inside].mean() < 0.5 or light[around].mean() < 0.5:
        return False
    # A line that runs through the letters is artwork and must be continued;
    # a stroke of the next column is not.
    dark = np.uint8((pixels.max(axis=2) < 200) & (cv2.dilate(other_text, _kernel(4)) == 0))
    touching = cv2.dilate(np.uint8((dark > 0) & around), _kernel(1)) > 0
    return np.count_nonzero(touching & (dark > 0) & inside) <= 2


# Lines from this height on, in pixels, are titles. Their glow and the most to
# cut off their box are given in line heights.
TITLE_SIZE = 90
TITLE_GLOW = 0.09
TITLE_CUT = 0.4
# A lower strip, in pixels, cannot hold a line of text.
BANNER_HEIGHT = 24
# How far a pixel may be from the colour of the title, and how much of the box
# must have that colour.
TITLE_COLOR = 48
TITLE_COVER = 0.12
# How much of a strip must have one colour to be a banner rather than artwork.
BANNER = 0.2


def _title_only(pixels: np.ndarray, polygon: np.ndarray, core: np.ndarray) -> np.ndarray | None:
    """Where the letters of a title can be in its box; None to use all of it.

    The box of a title is large enough to hold a banner or a text that was not
    read. A banner along its edge without any letter of the title must stay.
    """
    _, sides, _ = cv2.minAreaRect(np.float32(polygon))
    size = min(sides)
    if size < TITLE_SIZE:
        return None
    # What differs most from the middle of all colours is the lettering; its
    # outline and a banner differ less.
    away = np.abs(pixels.astype(np.int16) - np.median(pixels[core > 0], axis=0)).max(axis=2)
    color = _dominant_color(pixels[(core > 0) & (away >= 0.8 * np.percentile(away[core > 0], 95))]).astype(np.int16)
    letters = (np.abs(pixels.astype(np.int16) - color).max(axis=2) <= TITLE_COLOR) & (core > 0)
    if np.count_nonzero(letters) < TITLE_COVER * np.count_nonzero(core):
        return None
    letters = cv2.morphologyEx(np.uint8(letters), cv2.MORPH_OPEN, _kernel(2))
    result, cut = np.ones(core.shape, dtype=bool), False
    glow = round(size * TITLE_GLOW)
    for axis in (0, 1):
        box = np.flatnonzero(core.any(axis=1 - axis))
        used = np.flatnonzero(letters.any(axis=1 - axis))
        if not len(used):
            return None
        first, last = used[0] - glow, used[-1] + glow
        places = np.arange(core.shape[axis])
        for strip, outside in ((first - box[0], places < first), (box[-1] - last, places > last)):
            if not BANNER_HEIGHT <= strip <= TITLE_CUT * size:
                continue
            place = (outside, slice(None)) if axis == 0 else (slice(None), outside)
            colors = pixels[place][core[place] > 0]
            if np.mean(np.abs(colors.astype(np.int16) - _dominant_color(colors)).max(axis=1) <= 18) >= BANNER:
                result[place], cut = False, True
    return result if cut else None


# How wide an outline of the letters usually is at most, and ever, in sizes of a letter.
OUTLINE = 0.18
WIDE_OUTLINE = 0.3
# Strokes found in fewer parts of a line than this may not be all of its letters.
COMPLETE = 0.8
# How far the colour of a stroke may be from the usual one, of 255.
SAME_INK = 45
DARK_INK = 60
# Pixels in which an outline fades into the artwork. A rest of it makes the model draw more of it.
FADING = 3
# How much of what has the colour of the letters may be something else.
JOINED = 0.35


def _outline_width(gray: np.ndarray, ink: np.ndarray, most: int) -> int:
    """Pixels of an even light or dark outline around the strokes."""
    away = cv2.distanceTransform(255 - ink, cv2.DIST_L2, 5)
    light = float(np.median(gray[ink > 0])) < 128
    width = 0
    for distance in range(2, most + 1):
        ring = gray[(away > distance - 1) & (away <= distance)]
        if not len(ring) or np.mean(ring >= 225 if light else ring <= 30) < 0.7:
            break
        width = distance
    return width


def _strokes_only(gray: np.ndarray, core: np.ndarray, ink: np.ndarray, glyph_size: float) -> np.ndarray | None:
    """The strokes with their outline; None when they may not be all of the letters.

    The artwork between the strokes is better than any that is drawn anew.
    """
    ys, xs = np.nonzero(core)
    down = np.ptp(ys) >= np.ptp(xs)
    line = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1].any(axis=1 if down else 0)
    # In pieces of about half a letter, so that the paper between two letters does not count.
    step = max(4, round(glyph_size * 0.6))
    pieces = [line[start:start + step].any() for start in range(0, max(1, len(line) - step // 2), step)]
    if np.mean(pieces) < COMPLETE:
        return None
    # Strokes that touch artwork were left out of the ink. They have its colour.
    colour = float(np.median(gray[ink > 0]))
    most = max(4, math.ceil(glyph_size * WIDE_OUTLINE))
    outline = _outline_width(gray, ink, most)
    same = (np.abs(gray.astype(np.int16) - colour) <= SAME_INK) & (core > 0)
    # Only dark letters in a light outline that ends are told from artwork for certain.
    if colour > DARK_INK or not 2 <= outline < most or np.count_nonzero(same & (ink == 0)) > JOINED * np.count_nonzero(same):
        return None
    letters = cv2.bitwise_or(ink, np.uint8(same) * 255)
    # The inside of hollow letters, and spaces too small to be worth keeping.
    contours, _ = cv2.findContours(letters, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(letters)
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    holes = np.uint8((filled > 0) & (letters == 0)) * 255
    narrow = math.ceil(glyph_size * 0.08)
    deep = dilated(np.uint8(cv2.distanceTransform(holes, cv2.DIST_L2, 5) > narrow) * 255, narrow + 1)
    letters |= holes & ~deep
    return dilated(letters, outline + FADING)


def _is_only_outline(region: OCRRegion, white: np.ndarray, pixels: np.ndarray, left: int, top: int) -> bool:
    """Whether white around a text follows its strokes, with artwork instead of paper between them.

    ``white`` and ``pixels`` (gray) are the same part of the page, which starts at ``left`` and ``top``.
    """
    core = np.zeros(pixels.shape, dtype=np.uint8)
    for polygon in source_polygons(region):
        cv2.fillPoly(core, [np.rint(np.asarray(polygon, dtype=np.float64) - [left, top]).astype(np.int32)], 255)
    strokes = np.uint8((pixels < 110) & (core > 0))
    size = region.source_font_size or min(region.box.width, region.box.height)
    between = (core > 0) & (dilated(strokes * 255, max(3, math.ceil(size * OUTLINE)) + 1) == 0)
    if np.count_nonzero(between) < 0.04 * np.count_nonzero(core):
        return False
    return np.mean(white[between]) < 0.4


@dataclass(frozen=True)
class PreparedRegion:
    """What a region needs erased, before any artwork is redrawn."""

    left: int
    top: int
    pixels: np.ndarray
    ink: np.ndarray
    mask: np.ndarray
    filled: np.ndarray
    pending: np.ndarray
    text_box: Box
    # On paper of its own the original colour is right, and nothing hides it.
    on_paper: bool = False
    in_caption: bool = False
    # The tone of the glow around the letters, which an outline takes over.
    glow: np.ndarray | None = None
    # Only strokes are erased, and the artwork between them stays.
    strokes_only: bool = False


class TextReplacementBuilder:
    """Restore source lettering and its outline; preserve the surrounding art."""

    def __init__(self, image: Image.Image, regions: list[OCRRegion] | None = None,
                 inpainter: LocalBackgroundInpainter | None = None) -> None:
        self.pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
        self.regions = regions or []
        self.inpainter = inpainter
        self.restored: list[OCRRegion] = []
        self.japanese = not is_latin_page(self.regions)

    def _ink_mask(
        self, pixels: np.ndarray, polygon: np.ndarray, glyph_size: float,
        image_edges: tuple[bool, bool, bool, bool], ownership: np.ndarray, solid_balloon: bool, toned: bool = False,
        tone: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, bool, bool]:
        """The strokes, what to erase, its flat colour, whether it is a caption, and whether only strokes go."""
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        core = np.zeros(gray.shape, dtype=np.uint8)
        cv2.fillPoly(core, [np.rint(polygon).astype(np.int32)], 255)
        if not np.any(core):
            return core, core, None, False, False
        neural = self.inpainter is not None and self.inpainter.available

        bleed = max(1, min(3, math.ceil(glyph_size * 0.06)))
        support = dilated(core, bleed)
        surround = dilated(core, max(3, min(12, round(glyph_size * 0.5))))
        ring = (surround > 0) & (support == 0) & (ownership == 0)
        samples = pixels[ring] if np.count_nonzero(ring) >= 8 else pixels[core > 0]
        background = _dominant_color(samples)
        dark_ink = float(np.mean(background)) >= 128
        inner_background = _dominant_color(pixels[core > 0])
        if (float(np.mean(inner_background)) >= 128) == dark_ink:
            background = inner_background
        elif tone is not None and (float(np.mean(tone)) >= 128) != dark_ink:
            # The surroundings tell nothing about a light box on dark artwork.
            background, dark_ink = tone, not dark_ink
        caption = None
        if tone is None and not solid_balloon and (float(np.mean(inner_background)) >= 128) != dark_ink:
            caption = caption_paper(pixels, core, inner_background)
            if caption is not None:
                background, dark_ink = inner_background, not dark_ink
        left, top = polygon.min(axis=0)
        right, bottom = polygon.max(axis=0)
        # On black there is nothing to guess: what is light within the outline of a text is its
        # letters. Their white edges may run into ruby, a dash or a drawing, as one large piece.
        on_black = not solid_balloon and caption is None and is_on_black(gray, (left, top, right, bottom), EDGE_IN_PANEL)
        if on_black:
            background, dark_ink = np.median(pixels[(surround > 0) & (gray <= BLACK)], axis=0).astype(np.uint8), False
        if solid_balloon:
            # Tiny companion glyphs can occupy most of their own crop. Their
            # dominant color is ink, not the enclosing balloon's background.
            light = pixels[np.all(pixels >= 242, axis=2)]
            if len(light):
                background = np.median(light, axis=0).astype(np.uint8)
                dark_ink = True
        distances = np.max(np.abs(samples.astype(np.int16) - background), axis=1)
        flat_ratio = float(np.mean(distances <= 18))
        inner_distances = np.max(np.abs(pixels[core > 0].astype(np.int16) - background), axis=1)
        inner_flat_ratio = float(np.mean(inner_distances <= 18))
        uniform = (flat_ratio >= 0.70 and inner_flat_ratio >= 0.55) or (
            solid_balloon and int(background.min()) >= 242
        )
        # Mostly white, but a white patch would show between its dots.
        uniform &= not toned
        background_luma = float(cv2.cvtColor(background.reshape(1, 1, 3), cv2.COLOR_RGB2GRAY)[0, 0])
        signed_contrast = background_luma - gray if dark_ink else gray.astype(np.int16) - background_luma

        if max(flat_ratio, inner_flat_ratio) >= 0.72:
            # A white message on a gray screen is background, not light ink.
            # Signed contrast prevents its whole interior joining dark text.
            difference = signed_contrast
        else:
            # Local morphology follows a shaded or patterned background. It
            # also supports light lettering over dark artwork without turning
            # an entire dark OCR rectangle into an erase mask.
            # Use stroke scale rather than a whole-character kernel: a large
            # kernel can mistake a small gray message bubble for dark ink.
            radius = max(2, min(12, round(glyph_size * 0.25)))
            operation = cv2.MORPH_CLOSE if dark_ink else cv2.MORPH_OPEN
            local_background = cv2.morphologyEx(gray, operation, _kernel(radius))
            difference = (local_background.astype(np.int16) - gray if dark_ink
                          else gray.astype(np.int16) - local_background)
            difference = np.minimum(difference, signed_contrast + 8)

        strong_threshold = max(24.0, min(64.0, float(np.percentile(difference[core > 0], 90)) * 0.55))
        weak = np.uint8(difference >= max(8, strong_threshold * 0.25)) * 255
        components = np.uint8(difference >= strong_threshold) * 255
        strong = (difference >= strong_threshold) & (core > 0)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(components, connectivity=8)
        accepted = np.zeros(count, dtype=np.uint8)
        # Adjacent glyphs/columns can touch through anti-aliasing. Ownership is
        # the union of the original polygons, never their enclosing rectangle.
        overlaps = np.bincount(labels[ownership > 0], minlength=count)
        seeds = np.bincount(labels[strong], minlength=count)
        for label in range(1, count):
            x, y, width, height, area = stats[label]
            # A panel/balloon border crossing a glyph box extends outside the
            # OCR polygon. Do not erase that connected artwork with the text.
            if not seeds[label]:
                continue
            if on_black:
                accepted[label] = 255
                continue
            if overlaps[label] / max(1, area) < 0.45:
                continue
            if ((x == 0 and not image_edges[0]) or (y == 0 and not image_edges[1])
                    or (x + width == gray.shape[1] and not image_edges[2])
                    or (y + height == gray.shape[0] and not image_edges[3])):
                continue
            if not solid_balloon and max(width, height) > glyph_size * 3 and min(width, height) < max(2, glyph_size * 0.12):
                continue
            if not solid_balloon and max(width, height) > glyph_size * 2.5:
                component_points = cv2.findNonZero(np.uint8(labels[y:y + height, x:x + width] == label))
                (_, _), (side_a, side_b), _ = cv2.minAreaRect(component_points)
                if min(side_a, side_b) < max(side_a, side_b) * 0.22:
                    continue
            accepted[label] = 255

        if (uniform and neural and self.japanese and not solid_balloon and tone is None and caption is None
                and max(np.ptp(polygon, axis=0)) > SEVERAL_LETTERS * glyph_size):
            # Letters that touch a drawn line would stay with it, so the line is redrawn instead.
            kept = strong & (accepted[labels] == 0)
            uniform = np.count_nonzero(kept) <= JOINED_TO_ARTWORK * np.count_nonzero(strong)
        # Start with strong strokes, then recover only adjacent soft edges.
        # Low-contrast JPEG noise must not connect every glyph to a border.
        ink = cv2.bitwise_and(dilated(accepted[labels], 1), weak)
        extension = max(bleed, round(glyph_size * 0.45)) if solid_balloon else max(bleed, round(glyph_size * 0.20)) if neural else bleed
        ink = cv2.bitwise_and(ink, dilated(core, extension))
        # On artwork, a light outline often surrounds dark manga lettering.
        # Include that narrow halo so it cannot remain as an empty glyph.
        erase_bleed = bleed if uniform else max(bleed, min(9, math.ceil(glyph_size * 0.18))) if neural else max(bleed, min(5, math.ceil(glyph_size * 0.10)))
        mask, tight = dilated(ink, erase_bleed), None
        if caption is not None:
            # Only the letters go; the box and its shading stay.
            mask[cv2.erode(caption, _kernel(1)) == 0] = 0
        elif not uniform and neural:
            # The hollow counters and bright outlines also belong to a glyph.
            # Keeping them makes the old character readable after inpainting.
            # On artwork, the white outline and spaces inside the original
            # text strip must also be reconstructed. Otherwise those pixels
            # contaminate the background samples and retain a ghost glyph.
            if np.any(ink):
                tight = _strokes_only(gray, core, ink, glyph_size) if self.japanese else None
                mask = dilated(core, bleed + 1) if tight is None else tight
                title = _title_only(pixels, polygon, core) if tight is None else None
                if title is not None:
                    mask[~title] = 0
        mask = cv2.bitwise_and(mask, dilated(core, erase_bleed + extension))
        if uniform or not neural or caption is not None:
            mask[(components > 0) & (accepted[labels] == 0)] = 0
            if caption is not None:
                # The reader's outline can miss the dots around a sentence.
                marks = np.abs(pixels.astype(np.int16) - inner_background).max(axis=2) > SHADED
                marks &= (cv2.erode(caption, _kernel(3)) > 0) & (ownership == 0)
                marks &= dilated(core, max(1, round(glyph_size))) > 0
                mask |= cv2.dilate(np.uint8(marks) * 255, _kernel(2))
        else:
            # Preserve straight panel/balloon borders passing through a strip;
            # texture dots are reconstruction input, not protected borders.
            edges = cv2.Canny(gray, 60, 160)
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=24,
                                    minLineLength=max(35, round(glyph_size * 2.5)), maxLineGap=3)
            if lines is not None:
                outside_distance = cv2.distanceTransform(255 - core, cv2.DIST_L2, 3)
                for x1, y1, x2, y2 in lines[:, 0]:
                    if min(outside_distance[y1, x1], outside_distance[y2, x2]) >= glyph_size * 0.4:
                        cv2.line(mask, (x1, y1), (x2, y2), 0, 2)
        # Only use a flat fill when the surrounding color is actually uniform.
        # In all other cases inpainting reconstructs the masked strokes.
        return ink, mask, background if uniform else None, caption is not None, tight is not None

    def build(self, region: OCRRegion, *, background_mode: str | None = None) -> TextReplacement | None:
        prepared = self.prepare(region, background_mode=background_mode)
        return self.finish(prepared) if prepared is not None else None

    def prepare(self, region: OCRRegion, *, background_mode: str | None = None,
                paper: BalloonPaper | None = None,
                glow: tuple[np.ndarray, int, int] | None = None,
                shaded: tuple[np.ndarray, int, int] | None = None) -> PreparedRegion | None:
        main_polygons = source_polygons(region)
        polygons = [*main_polygons, *region.annotation_polygons]
        if not polygons or any(len(polygon) < 3 for polygon in polygons):
            return None
        points = np.asarray([point for polygon in polygons for point in polygon], dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            return None
        height, width = self.pixels.shape[:2]
        glyph_size = region.source_font_size or min(region.box.width, region.box.height)
        if not math.isfinite(glyph_size) or glyph_size <= 0:
            return None
        padding = (max(16, min(96, math.ceil(glyph_size * 1.5))) if self.inpainter is not None and self.inpainter.available
                   else max(8, min(40, math.ceil(glyph_size * 0.75))))
        left = max(0, math.floor(float(points[:, 0].min())) - padding)
        top = max(0, math.floor(float(points[:, 1].min())) - padding)
        right = min(width, math.ceil(float(points[:, 0].max())) + padding + 1)
        bottom = min(height, math.ceil(float(points[:, 1].max())) + padding + 1)
        if right <= left or bottom <= top:
            return None
        pixels = self.pixels[top:bottom, left:right].copy()
        ink = np.zeros(pixels.shape[:2], dtype=np.uint8)
        mask = np.zeros_like(ink)
        ownership = np.zeros_like(ink)
        for polygon in polygons:
            local_polygon = np.asarray(polygon, dtype=np.float64) - [left, top]
            cv2.fillPoly(ownership, [np.rint(local_polygon).astype(np.int32)], 255)
        fills: list[tuple[np.ndarray, np.ndarray]] = []
        captions: list[bool] = []
        tone = paper.tone if paper is not None else None
        if glow is not None:
            component, x, y = glow
            tone = np.median(self.pixels[y:y + component.shape[0], x:x + component.shape[1]][component > 0], axis=0).astype(np.uint8)
        toned = background_mode != "white" and paper is None and has_dots(
            (pixels.min(axis=2) < WHITE_PIXEL_THRESHOLD) & (ownership == 0))

        def strokes_of(column: tuple[int, list]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, bool, bool]:
            index, polygon = column
            local_polygon = np.asarray(polygon, dtype=np.float64) - [left, top]
            extents = [float(np.ptp(local_polygon[:, 0])), float(np.ptp(local_polygon[:, 1]))]
            # Companion components may be a narrow "i" stem or one kanji
            # stroke. Its short side is a stroke width, not a font size.
            local_size = min(extents) if index < len(main_polygons) else max(extents)
            return self._ink_mask(
                pixels, local_polygon, min(glyph_size, max(3, local_size)),
                (left == 0, top == 0, right == width, bottom == height), ownership, background_mode == "white", toned, tone,
            )

        tight: list[bool] = []
        for index, (local_ink, local_mask, fill, caption, strokes_only) in enumerate(for_each_column(strokes_of, enumerate(polygons))):
            mask |= local_mask
            tight.append(strokes_only)
            if index < len(main_polygons):
                ink |= local_ink
                captions.append(caption)
            if fill is not None:
                fills.append((local_mask, fill))

        def on_crop(component: np.ndarray, x: int, y: int) -> np.ndarray:
            whole = np.zeros_like(mask)
            shape = with_holes(component)[1:-1, 1:-1]
            x0, y0 = max(left, x), max(top, y)
            x1, y1 = min(right, x + shape.shape[1]), min(bottom, y + shape.shape[0])
            whole[y0 - top:y1 - top, x0 - left:x1 - left] = shape[y0 - y:y1 - y, x0 - x:x1 - x] * 255
            return whole

        if glow is not None:
            # The glow fades out over a few pixels.
            mask |= dilated(on_crop(*glow), 3)
            fills = []
        if shaded is not None:
            # The letters with their glow, up to the outline. The paper between them is redrawn as well.
            mask = dilated(ownership, max(2, math.ceil(letter_size(region) * GLOW))) & cv2.erode(on_crop(*shaded), _kernel(2))
            mask |= ink
            fills = []
        other_text = np.zeros_like(mask)
        for other in self.regions:
            if other.id == region.id:
                continue
            for polygon in [*source_polygons(other), *other.annotation_polygons]:
                points = np.asarray(polygon, dtype=np.float64) - [left, top]
                if points.ndim == 2 and points.shape[1] == 2 and len(points) >= 3 and np.isfinite(points).all():
                    cv2.fillPoly(other_text, [np.rint(points).astype(np.int32)], 255)
        protected = (cv2.dilate(other_text, _kernel(2)) > 0) & (ownership == 0)
        mask[protected] = 0
        ink[protected] = 0
        if not np.any(ink):
            return None

        # Tighten the layout to real source ink, independently of the wider
        # restoration support needed for anti-aliasing and small furigana.
        ys, xs = np.nonzero(ink)
        text_left = max(region.box.x, left + int(xs.min()))
        text_top = max(region.box.y, top + int(ys.min()))
        text_right = min(region.box.x + region.box.width, left + int(xs.max()) + 1)
        text_bottom = min(region.box.y + region.box.height, top + int(ys.max()) + 1)
        if text_right <= text_left or text_bottom <= text_top:
            return None
        text_box = Box(x=text_left, y=text_top, width=text_right - text_left, height=text_bottom - text_top)

        pending = mask.copy()
        base = pixels.copy()
        for local_mask, fill in fills:
            filled = (local_mask > 0) & (mask > 0)
            base[filled] = fill
            pending[filled] = 0
        # Around strokes alone there is only their outline, so the whole lines are looked at.
        lines = pending | (dilated(ownership, 3) & ~np.uint8(protected * 255)) if any(tight) else pending
        if np.any(pending) and not toned and shaded is None and _on_white_paper(pixels, lines, other_text) and not (
                self.japanese and _is_only_outline(region, pixels.min(axis=2) >= 245, cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY), left, top)):
            base[pending > 0] = 255
            pending[:] = 0
        if paper is not None:
            painted = lettering(region, self.regions, paper, pixels, left, top)
            surrounded, beyond = letters_outside(paper, pixels, ink, left, top, letter_size(region))
            painted |= surrounded & ~protected
            beyond &= (pending > 0) & ~painted
            if paper.closed:
                beyond[:] = False
                outside = ~painted & ~paper.inside(left, top, pixels.shape[1], pixels.shape[0])
                base[outside] = pixels[outside]
                mask[outside] = pending[outside] = 0
            # Besides those, only ends of letters close to the outline are left to redraw.
            strokes = (pending > 0) & ~painted & ~beyond & stroke_ends(paper, pixels, painted)
            mask[(pending > 0) & ~strokes & ~beyond] = 0
            base[painted] = paper.paint(np.count_nonzero(painted))
            mask[painted] = 255
            if np.any(strokes):
                base = cv2.inpaint(base, np.uint8(strokes), 3, cv2.INPAINT_TELEA)
            pending[:] = 0
            pending[beyond] = 255
            return self._with_rest_of_balloon(
                PreparedRegion(left, top, pixels, ink, mask, base, pending, text_box, on_paper=True), region, paper)
        in_caption = bool(captions) and all(captions) and shaded is None
        if in_caption or shaded is not None and not on_graphics_card():
            # Even shading continues well without the model. In a balloon the model is
            # better, but it takes seconds on the CPU and nothing is hidden there.
            base = cv2.inpaint(base, pending, 3, cv2.INPAINT_TELEA)
            pending[:] = 0
        return PreparedRegion(left, top, pixels, ink, mask, base, pending, text_box,
                              on_paper=background_mode == "white", in_caption=in_caption, glow=tone if glow is not None else None,
                              strokes_only=all(tight) and glow is None and shaded is None)

    def _with_rest_of_balloon(self, part: PreparedRegion, region: OCRRegion, paper: BalloonPaper) -> PreparedRegion:
        rest = rest_of_balloon(region, self.regions, paper, self.pixels)
        if not np.any(rest):
            return part
        ys, xs = np.nonzero(rest)
        rows, columns = part.mask.shape
        left, top = min(part.left, paper.left + int(xs.min())), min(part.top, paper.top + int(ys.min()))
        right = max(part.left + columns, paper.left + int(xs.max()) + 1)
        bottom = max(part.top + rows, paper.top + int(ys.max()) + 1)
        pixels = self.pixels[top:bottom, left:right].copy()
        base, frame = pixels.copy(), (slice(part.top - top, part.top - top + rows), slice(part.left - left, part.left - left + columns))
        layers = [np.zeros(pixels.shape[:2], dtype=np.uint8) for _ in range(3)]
        for layer, known in zip(layers, (part.ink, part.mask, part.pending)):
            layer[frame] = known
        ink, mask, pending = layers
        base[frame] = part.filled
        fresh = np.zeros_like(mask, dtype=bool)
        fresh[ys + paper.top - top, xs + paper.left - left] = True
        fresh &= mask == 0
        base[fresh] = paper.paint(np.count_nonzero(fresh))
        mask[fresh] = 255
        return PreparedRegion(left, top, pixels, ink, mask, base, pending, part.text_box, on_paper=True)

    def finish(self, region: PreparedRegion) -> TextReplacement | None:
        left, top, pixels, ink, mask = region.left, region.top, region.pixels, region.ink, region.mask
        base, pending = region.filled, region.pending
        restored = (self.inpainter.restore(base, pending, left, top) if self.inpainter is not None
                    else cv2.inpaint(base, pending, 3, cv2.INPAINT_TELEA) if np.any(pending) else base)
        if not np.any(mask):
            return None
        ys, xs = np.nonzero(mask)
        # A transparent one-pixel border avoids color bleeding at a crop edge
        # when Chrome scales the restoration back to CSS pixels.
        patch_left, patch_top = max(0, int(xs.min()) - 1), max(0, int(ys.min()) - 1)
        patch_right = min(pixels.shape[1], int(xs.max()) + 2)
        patch_bottom = min(pixels.shape[0], int(ys.max()) + 2)
        rgba = np.dstack((restored, mask))[patch_top:patch_bottom, patch_left:patch_right]
        rgba[rgba[:, :, 3] == 0, :3] = 0
        output = BytesIO()
        Image.fromarray(rgba).save(output, format="PNG")
        ink_pixels = pixels[ink > 0]
        contrast = np.max(np.abs(ink_pixels.astype(np.int16) - (restored[ink > 0] if region.glow is None else region.glow)), axis=1)
        # Most of a thin letter is its soft edge, which would turn black into grey.
        core = np.median(contrast) if region.on_paper else np.percentile(contrast, 80)
        color = np.median(ink_pixels[contrast >= core], axis=0).astype(np.uint8)
        around = 0 if region.in_caption or region.on_paper else min(region.text_box.width, region.text_box.height, 40) / 2
        x0, y0 = max(0, int(region.text_box.x - left - around)), max(0, int(region.text_box.y - top - around))
        x1 = int(region.text_box.x + region.text_box.width - left + around) + 1
        y1 = int(region.text_box.y + region.text_box.height - top + around) + 1
        ground = restored[y0:y1, x0:x1].reshape(-1, 3)
        if region.glow is not None:
            # Black on a white outline, as it was lettered.
            color = readable_color(color, region.glow[None], READABLE)
            outline = region.glow
        else:
            color = readable_color(color, ground, VISIBLE if region.on_paper else READABLE)
            outline = None if region.on_paper else outline_for(color, ground)
        return TextReplacement(
            background_patch=BackgroundPatch(
                box=Box(x=left + patch_left, y=top + patch_top,
                        width=patch_right - patch_left, height=patch_bottom - patch_top),
                image_data_url="data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii"),
            ),
            text_box=region.text_box,
            text_color="#{:02x}{:02x}{:02x}".format(*color),
            text_outline="#{:02x}{:02x}{:02x}".format(*outline) if outline is not None else None,
        )


def _caption_around(region: OCRRegion, pixels: np.ndarray) -> tuple[np.ndarray, int, int] | None:
    """A box with a shaded paper of its own around a level text, and where it starts."""
    box, reach = region.box, round(2 * letter_size(region))
    left, top = max(0, int(box.x) - reach), max(0, int(box.y) - reach)
    crop = pixels[top:int(box.y + box.height) + reach, left:int(box.x + box.width) + reach]
    core = np.zeros(crop.shape[:2], dtype=np.uint8)
    core[int(box.y) - top:int(box.y + box.height) - top, int(box.x) - left:int(box.x + box.width) - left] = 1
    inside = caption_paper(crop, core, _dominant_color(crop[core > 0])) if core.any() else None
    if inside is None:
        return None
    x, y, width, height = cv2.boundingRect(inside)
    return inside[y:y + height, x:x + width], left + x, top + y


def _with_whole_caption(
    shape: LayoutShape | None, region: OCRRegion, regions: list[OCRRegion], classifier: OverlayBackgroundClassifier, pixels: np.ndarray,
) -> LayoutShape | None:
    """The box of a caption where only a part of it, or nothing, was found."""
    caption = _caption_around(region, pixels)
    if caption is None:
        return shape
    inside, left, top = caption
    for other in regions:
        x, y = round(other.box.x + other.box.width / 2) - left, round(other.box.y + other.box.height / 2) - top
        if other.id != region.id and 0 <= y < inside.shape[0] and 0 <= x < inside.shape[1] and inside[y, x]:
            return shape
    whole = balloon_shape(region, None, classifier, [region], caption)
    return whole if whole and (shape is None or _room(shape) < MOST_OF_CAPTION * _room(whole)) else shape


def _with_whole_box(
    shape: LayoutShape | None, region: OCRRegion, regions: list[OCRRegion], classifier: OverlayBackgroundClassifier,
    outlined: tuple[np.ndarray, int, int] | None,
) -> LayoutShape | None:
    """The room inside the outline where only the white part of shaded paper, or nothing, was found."""
    whole = balloon_shape(region, None, classifier, regions, outlined) if outlined is not None else None
    return whole if whole and (shape is None or _room(shape) < MOST_OF_CAPTION * _room(whole)) else shape


# A box counts as found when at least this much of it is used.
MOST_OF_CAPTION = 0.8


def _room(shape: LayoutShape) -> float:
    return shape.row_height * sum(end - start for start, end in shape.spans)


def _normalized(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split())


def translation_needs_restoration(region: OCRRegion, translated: TranslationResult | None) -> bool:
    return bool(translated and translated.success and translated.translated_text.strip()
                and _normalized(translated.translated_text) != _normalized(region.source_text))


# Dialogue has far fewer pieces of missed ruby than this in one balloon. More
# are a pattern; each would be erased by itself, a minute for a whole pattern.
MOST_MISSED_PIECES = 200


def complete_balloon_ink(
    regions: list[OCRRegion], classifier: OverlayBackgroundClassifier,
) -> list[OCRRegion]:
    """Keep missed small companion glyphs from surviving beside a translation.

    Only inspect holes inside a confirmed enclosed balloon. Assign uncovered
    ink to its nearest parallel OCR block; never use a whole balloon as a fill
    or as a shared translation position.
    """
    groups: dict[int, list[int]] = {}
    additions: dict[int, list[list[list[float]]]] = {}
    for index, region in enumerate(regions):
        component_id = _region_background(region, classifier).component_id
        if component_id is not None:
            groups.setdefault(component_id, []).append(index)
    for component_id, owners in groups.items():
        left, top, width, height, _ = map(int, classifier.stats[component_id])
        component = np.uint8(classifier.labels[top:top + height, left:left + width] == component_id) * 255
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        interior = np.zeros_like(component)
        cv2.drawContours(interior, contours, -1, 255, cv2.FILLED)
        interior = cv2.erode(interior, _kernel(1))
        ink = np.uint8((classifier.pixels[top:top + height, left:left + width] < 225) & (interior > 0))
        covered = np.zeros_like(component)
        for region in regions:
            for polygon in [*source_polygons(region), *region.annotation_polygons]:
                points = np.asarray(polygon, dtype=np.float64) - [left, top]
                if points.ndim == 2 and points.shape[1] == 2 and len(points) >= 3 and np.isfinite(points).all():
                    cv2.fillPoly(covered, [np.rint(points).astype(np.int32)], 255)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        overlaps = np.bincount(labels[covered > 0], minlength=count)
        missed = np.flatnonzero((stats[:, 4] >= 2) & (overlaps < 0.99 * stats[:, 4]))
        missed = missed[missed > 0]
        rooms = [room for index in owners if (room := room_of_spiky_balloon(regions[index], component_id, classifier))]
        if rooms:
            # The short lines of the outline are no lettering.
            inside = np.zeros_like(component)
            for room, x, y in rooms:
                inside[y - top:y - top + room.shape[0], x - left:x - left + room.shape[1]] |= with_holes(room)[1:-1, 1:-1]
            missed = missed[np.bincount(labels[inside > 0], minlength=count)[missed] >= 0.9 * stats[missed, 4]]
        if len(missed) > MOST_MISSED_PIECES:
            continue
        for label in missed:
            x, y, w, h, area = map(int, stats[label])
            x, y = left + x, top + y
            candidates = []
            fallback_candidates = []
            for index in owners:
                region = regions[index]
                box = region.box
                font = region.source_font_size or min(box.width, box.height)
                if max(w, h) > max(16, font * 4) or min(w, h) > font * 1.8:
                    continue
                dx = max(0, box.x - x - w, x - box.x - box.width)
                dy = max(0, box.y - y - h, y - box.y - box.height)
                # The end punctuation can continue a missed companion column,
                # rather than the original OCR column. Use already assigned
                # ink for alignment, but keep distance anchored to the source.
                companions = [*region.annotation_polygons, *additions.get(index, [])]
                if companions:
                    points = np.asarray([point for polygon in companions for point in polygon])
                    if points.ndim == 2 and points.shape[1] == 2 and np.isfinite(points).all():
                        bx, by = min(box.x, points[:, 0].min()), min(box.y, points[:, 1].min())
                        right = max(box.x + box.width, points[:, 0].max())
                        bottom = max(box.y + box.height, points[:, 1].max())
                        box = Box(x=bx, y=by, width=right - bx, height=bottom - by)
                parallel_overlap = (min(y + h, box.y + box.height) - max(y, box.y)) / max(1, h) if region.orientation == "vertical" else (
                    min(x + w, box.x + box.width) - max(x, box.x)
                ) / max(1, w)
                continuation_overlap = (min(x + w, box.x + box.width) - max(x, box.x)) / max(1, w) if region.orientation == "vertical" else (
                    min(y + h, box.y + box.height) - max(y, box.y)
                ) / max(1, h)
                distance = math.hypot(dx, dy) / max(1, font)
                # A bounded white component contains text, punctuation, and
                # whitespace but no open panel artwork. Keep a nearest-owner
                # fallback for OCR-missed continuation glyphs farther down the
                # same narration column. Covered neighboring OCR text is
                # excluded above and stays protected in its own region.
                fallback_candidates.append((distance, index))
                if (parallel_overlap >= 0.5 and distance <= 1.25) or (continuation_overlap >= 0.5 and distance <= 1.5):
                    candidates.append((distance, index))
            if not candidates:
                candidates = fallback_candidates
            candidates.sort()
            # Every uncovered, glyph-sized dark component is already inside a
            # confirmed bounded white area. When two OCR blocks are equally
            # close, assigning it to either restoration is safer than leaving
            # a readable kana/kanji stroke behind.
            if not candidates:
                continue
            owner = candidates[0][1]
            additions.setdefault(owner, []).append([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    return [region.model_copy(update={
        "annotation_polygons": [*region.annotation_polygons, *additions.get(index, [])],
    }) for index, region in enumerate(regions)]


def expected_translations(regions: list[OCRRegion]) -> list[TranslationResult]:
    """Guess which regions will be translated so restoration can start early.

    On a page with Japanese dialogue, Latin readings in capitals are mostly
    scenery or signs that come back unchanged, while words are translated. A
    wrong guess only costs time because that region is then restored late.
    """
    def unchanged(region: OCRRegion) -> bool:
        text = region.source_text
        return region.script_candidate == "latin" and sum(map(str.islower, text)) <= sum(map(str.isupper, text))

    dialogue = any(region.script_candidate != "latin" for region in regions) and not is_latin_page(regions)
    return [TranslationResult(
        id=region.id, source_text=region.source_text, translated_text="\u2026 translated",
        success=not dialogue or not unchanged(region),
    ) for region in regions]


def finish_restoration(
    image: Image.Image, prepared: list[ImageRegion], regions: list[OCRRegion], expected: list[TranslationResult],
    translations: list[TranslationResult], redraw: bool = True,
) -> list[ImageRegion]:
    """Attach the final text to the early restoration.

    Restoration pixels depend on which regions are replaced, never on the text.
    Where the guess was wrong, only that region is dropped or restored now;
    redrawing the whole page for it took longer than everything else.
    """
    if [region.id for region in prepared] != [region.id for region in regions]:
        return prepare_image_regions(image, regions, translations, redraw=redraw)
    guessed = {result.id: result for result in expected}
    actual = {result.id: result for result in translations}
    late = {
        region.id for region in regions
        if translation_needs_restoration(region, actual.get(region.id))
        and not translation_needs_restoration(region, guessed.get(region.id))
    }
    restored_late = {
        region.id: region for region in prepare_image_regions(image, regions, translations, only=late, redraw=redraw)
    } if late else {}
    output = []
    for region, image_region in zip(regions, prepared):
        if region.id in late:
            output.append(restored_late[region.id])
            continue
        text, error = _final_text(region, actual.get(region.id))
        if text and image_region.background_patch is None:
            text, error = "", NOT_SEPARATED
        update = {"translated_text": text, "translation_success": bool(text), "translation_error": error}
        if not text:
            update |= {"text_box": None, "layout_shape": None, "background_patch": None, "text_color": None, "text_outline": None, "text_angle": None}
        output.append(image_region.model_copy(update=update))
    return output


NOT_SEPARATED = "The letters could not be told from the artwork"


def _final_text(region: OCRRegion, translated: TranslationResult | None) -> tuple[str, str | None]:
    text = translated.translated_text.strip() if translated and translated.success else ""
    if text and _normalized(text) == _normalized(region.source_text):
        return "", "The translation is the same as the original"
    return text, translated.error if translated else "No translation"


def prepare_image_regions(
    image: Image.Image, regions: list[OCRRegion], translations: list[TranslationResult],
    on_region: Callable[[ImageRegion], None] | None = None, only: set[str] | None = None, redraw: bool = True,
) -> list[ImageRegion]:
    """Restore the artwork of every translated region, or of those in ``only``.

    Without ``redraw`` it is filled from the colours beside it, not by the model.
    """
    by_id = {result.id: result for result in translations}
    latin = is_latin_page(regions)
    classifier = OverlayBackgroundClassifier(image, cut_tails=latin) if regions else None
    if classifier is not None:
        classifier.texts = [] if latin else regions
        regions = complete_balloon_ink(regions, classifier)
    builder = TextReplacementBuilder(image, regions)
    active = [region for region in regions if translation_needs_restoration(region, by_id.get(region.id))]
    inpainter = LocalBackgroundInpainter(builder.pixels, active, allowed=redraw)
    builder.inpainter, builder.restored = inpainter, active
    try:
        return _build_translated_regions(regions, by_id, classifier, builder, on_region, only)
    finally:
        inpainter.close()


def _build_translated_regions(
    regions: list[OCRRegion], by_id: dict[str, TranslationResult],
    classifier: OverlayBackgroundClassifier | None, builder: TextReplacementBuilder,
    on_region: Callable[[ImageRegion], None] | None = None, only: set[str] | None = None,
) -> list[ImageRegion]:
    output: dict[str, ImageRegion] = {}
    latin = is_latin_page(regions)
    ids = [region.id for region in regions]
    backgrounds = dict(zip(ids, for_each(
        lambda region: _region_background(region, classifier) if classifier else OverlayBackgroundAnalysis("outline"), regions)))
    glows = dict(zip(ids, for_each(
        lambda region: glow_area(region, backgrounds[region.id].component_id, classifier), regions))) if classifier else {}
    for region in regions:
        if glows.get(region.id) is not None and _caption_around(region, builder.pixels) is not None:
            # The shading of a box can leave paper of the same shape.
            glows[region.id] = None
        if glows.get(region.id) is not None:
            backgrounds[region.id] = OverlayBackgroundAnalysis("outline")
    components = {name: background.component_id for name, background in backgrounds.items()}
    outlined = {} if latin or classifier is None else dict(zip(ids, for_each(
        lambda region: outlined_box(region, regions, classifier.pixels) if _final_text(region, by_id.get(region.id))[0] else None, regions)))
    shaded = {region.id: outlined[region.id] for region in regions if outlined.get(region.id) is not None
              and is_shaded(outlined[region.id], region, classifier.pixels)}
    for name in shaded:
        # White in it is only the lightest part of the paper, or the glow of the letters.
        backgrounds[name], glows[name] = OverlayBackgroundAnalysis("outline"), None

    def attempt(region: OCRRegion, step: Callable):
        try:
            return step()
        except (cv2.error, ValueError, OverflowError, RuntimeError, OSError):
            logger.exception("Could not prepare text restoration for %s", region.id)
            return None

    def finish(region: OCRRegion, prepared: PreparedRegion | None) -> None:
        text, error = _final_text(region, by_id.get(region.id))
        background = backgrounds[region.id]
        replacement = attempt(region, lambda: builder.finish(prepared)) if prepared is not None else None
        if text and replacement is None:
            text, error = "", NOT_SEPARATED
        shape = balloon_shape(region, components[region.id], classifier, regions) if replacement else None
        turned = writing_angle(region) if latin and replacement and shape is None and region.orientation == "horizontal" else None
        if latin and replacement and turned is None and region.orientation == "horizontal":
            shape = _with_whole_caption(shape, region, regions, classifier, builder.pixels)
        elif replacement and not latin:
            shape = _with_whole_box(shape, region, regions, classifier, outlined.get(region.id))
        output[region.id] = ImageRegion(
            **region.model_dump(), translated_text=text,
            translation_success=bool(text and replacement), translation_error=error,
            background_mode=background.mode,
            text_box=turned[1] if turned else replacement.text_box if replacement else None,
            text_angle=turned[0] if turned else None,
            layout_shape=shape,
            background_patch=replacement.background_patch if replacement else None,
            text_color=replacement.text_color if replacement else None,
            text_outline=replacement.text_outline if replacement else None,
        )
        if on_region:
            on_region(output[region.id])

    def prepare(region: OCRRegion) -> PreparedRegion | None:
        if not _final_text(region, by_id.get(region.id))[0] or only is not None and region.id not in only:
            return None
        background = backgrounds[region.id]
        return attempt(region, lambda: builder.prepare(
            region, background_mode=background.mode,
            paper=find_paper(region, background.component_id, classifier, builder.pixels) if classifier and region.id not in shaded else None,
            glow=glows.get(region.id), shaded=shaded.get(region.id),
        ))

    # Every region is restored from the original pixels, so the order is free:
    # plain balloons take milliseconds and need not wait for redrawn artwork.
    redrawn: list[tuple[OCRRegion, PreparedRegion]] = []
    for region, prepared in in_order(prepare, sorted(regions, key=lambda region: backgrounds[region.id].mode != "white")):
        if prepared is not None and np.any(prepared.pending):
            redrawn.append((region, prepared))
        else:
            finish(region, prepared)
    if redrawn and builder.inpainter is not None:
        # Artwork that shows between the strokes tells the model what belongs behind them.
        builder.inpainter.cover([region for region in builder.restored if region.id not in {
            region.id for region, prepared in redrawn if prepared.strokes_only}])
        builder.inpainter.share_tiles([(prepared.pending, prepared.left, prepared.top) for _, prepared in redrawn])
    for region, prepared in redrawn:
        finish(region, prepared)
    return [output[region.id] for region in regions]
