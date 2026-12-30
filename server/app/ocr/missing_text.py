"""Recover dialogue the fast detector never boxed.

The lightweight page detector keeps most dialogue but skips some thin or short
lines entirely. A second, more precise detector proposes boxes; only places the
first pass left empty are recognized. Results must read as Japanese with a
strict confidence so screentone, scenery and drawn effects stay untouched. A
less certain reading over artwork, as in a balloon the picture shows through,
counts when a second reader sees the same words.
"""
from __future__ import annotations

import asyncio
import logging
import math
import re
from collections.abc import Awaitable, Callable
from difflib import SequenceMatcher

from PIL import Image, ImageOps

from app.models.schemas import Box, OCRRegion
from app.ocr.overlay_background import OverlayBackgroundClassifier

logger = logging.getLogger(__name__)

JAPANESE = re.compile(r"[ぁ-んァ-ヶ一-龯]")
HAN = re.compile(r"[一-龯]")
MEANINGFUL = re.compile(r"[A-Za-z0-9가-힣ぁ-んァ-ヶ一-龯]")
RELIABLE_CONFIDENCE = 0.6
PAPER_CONFIDENCE, ART_CONFIDENCE = 0.65, 0.85
# How sure the second reader must be, and how much of the letters must agree. On
# 64 pages no pattern or drawing passed; readings of real words did.
SECOND_CONFIDENCE, AGREEMENT = 0.85, 0.6
MINIMUM_SIDE = 9
MAXIMUM_CANDIDATES = 48
# GPU memory of the detector grows with its input. On 40 comic pages 1.3
# megapixels found the same dialogue as the full 2.28, in 1.8 instead of 3.2 GB,
# so it fits beside the translation model on an 8 GB card. The smaller size is
# for a GPU that other programs share; it missed one short word more.
DETECTOR_PIXELS = 1_300_000
SMALL_DETECTOR_PIXELS = 1_040_000
DETECTOR_MIB = 1450


class MissingTextError(RuntimeError):
    """Supplementary detection failed; first-pass regions remain usable."""


def _bounds(points) -> tuple[float, float, float, float]:
    xs, ys = [float(p[0]) for p in points], [float(p[1]) for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _is_paper(pixels, bounds) -> bool:
    x1, y1, x2, y2 = (max(0, int(v)) for v in bounds)
    crop = pixels[y1:y2, x1:x2]
    return bool(crop.size) and float((crop >= 235).mean()) >= 0.6


def accept_reading(text: str, confidence: float, on_paper: bool) -> bool:
    letters = MEANINGFUL.findall(text)
    japanese = JAPANESE.findall(text)
    if not japanese or len(japanese) * 2 < len(letters):
        return False
    if len(letters) == 1:
        # Dialogue punctuation makes a lone letter far less likely to be art.
        if on_paper and re.search(r"[….？?！!]", text):
            return confidence >= 0.75
        if HAN.search(text):
            return confidence >= 0.9
        return on_paper and confidence >= 0.93
    return confidence >= (PAPER_CONFIDENCE if on_paper else ART_CONFIDENCE)


def is_doubtful(text: str, confidence: float) -> bool:
    """Whether a refused reading may be words over artwork, which a second reader can settle."""
    return len(JAPANESE.findall(text)) >= 2 and confidence < ART_CONFIDENCE and accept_reading(text, confidence, True)


def agrees(text: str, second: str, confidence: float) -> bool:
    """Whether the second reader sees the same letters."""
    first, other = "".join(MEANINGFUL.findall(text)), "".join(MEANINGFUL.findall(second))
    return confidence >= SECOND_CONFIDENCE and SequenceMatcher(None, first, other, autojunk=False).ratio() >= AGREEMENT


def is_reliable(region: OCRRegion) -> bool:
    """Whether a first-pass box should block a more precise second reading."""
    if region.confidence < RELIABLE_CONFIDENCE:
        return False
    box = region.box
    # A short vertical word fused with its furigana looks like a square
    # horizontal box and is filtered later as a drawn effect.
    return not (
        region.orientation == "horizontal" and len(MEANINGFUL.findall(region.source_text)) <= 2
        and box.height >= box.width * 0.75 and box.width * box.height > 900
    )


def detector_side(width: int, height: int, pixels: int) -> int:
    """Longest side, in the detector's steps of 32, that keeps within ``pixels``."""
    longest = max(width, height)
    side = min(2048, longest, math.sqrt(pixels * longest / min(width, height)))
    return max(32, int(side // 32) * 32)


def _is_reading_of(kana: OCRRegion, bases: list[OCRRegion]) -> bool:
    a = kana.box
    for base in bases:
        b = base.box
        if base.orientation != "vertical" or not HAN.search(base.source_text) or a.width > b.width * 0.9:
            continue
        overlap = min(a.y + a.height, b.y + b.height) - max(a.y, b.y)
        if overlap >= a.height * 0.7 and -b.width * 0.35 <= a.x - (b.x + b.width) <= max(8.0, b.width * 0.35):
            return True
    return False


def hesitation_glyph(pixels, bounds) -> tuple[tuple[int, int, int, int], str, str] | None:
    """Find the single letter of a vertical ``……ぼ`` / ``い…`` style line.

    Rotated line recognition confuses one glyph surrounded by dots. Returning
    the upright glyph box plus its leading/trailing ellipsis avoids that.
    """
    import numpy as np

    x1, y1, x2, y2 = (max(0, int(round(v))) for v in bounds)
    ink = pixels[y1:y2, x1:x2] < 160
    if ink.size == 0:
        return None
    width = x2 - x1
    rows = np.flatnonzero(ink.any(axis=1))
    if not len(rows):
        return None
    runs = [(int(run[0]), int(run[-1])) for run in np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1)]
    parts = []
    for top, bottom in runs:
        columns = np.flatnonzero(ink[top:bottom + 1].any(axis=0))
        dot = columns[-1] - columns[0] + 1 <= width * 0.25 and bottom - top + 1 <= width * 0.45
        if not dot and parts and not parts[-1][2] and top - parts[-1][1] <= width * 0.3:
            parts[-1] = (parts[-1][0], bottom, False)
        else:
            parts.append((top, bottom, bool(dot)))
    glyphs = [index for index, part in enumerate(parts) if not part[2]]
    if len(glyphs) != 1 or len(parts) < 3:
        return None
    index = glyphs[0]
    top, bottom, _ = parts[index]
    if not width * 0.25 <= bottom - top + 1 <= width * 1.5:
        return None
    height, full_width = pixels.shape
    box = (max(0, x1 - 3), max(0, y1 + top - 4), min(full_width, x2 + 3), min(height, y1 + bottom + 5))
    return box, "…" if index else "", "…" if index < len(parts) - 1 else ""


def keep_short_balloon_words(regions: list[OCRRegion], classifier: OverlayBackgroundClassifier) -> list[OCRRegion]:
    """A confidently read lone kanji in a balloon (``誰?``) is dialogue, not art."""
    output = []
    for region in regions:
        letters = MEANINGFUL.findall(region.source_text)
        if (
            region.orientation == "horizontal" and len(letters) == 1 and HAN.search(region.source_text)
            and region.confidence >= 0.9 and region.box.width * region.box.height > 900
            and region.box.height >= region.box.width * 0.75
            and classifier.classify(region.box) == "white"
        ):
            region = region.model_copy(update={"orientation": "vertical"})
        output.append(region)
    return output


async def recover_missing_text(
    engine: object, detector: object, original: Image.Image, processed: Image.Image, scale: float,
    regions: list[OCRRegion], detector_pixels: int = DETECTOR_PIXELS,
    read_again: Callable[[tuple[int, int, int, int]], Awaitable[tuple[str, float]]] | None = None,
    plain: Image.Image | None = None,
) -> list[OCRRegion]:
    """``plain`` is ``processed`` without the stronger contrast, for a second look.

    The contrast brings out thin lettering, but also the artwork behind a balloon.
    """
    from app.ocr.detector import (
        _direct_text_recognition_model, _direct_text_result, _is_ruby_annotation, script_candidate, source_polygons,
    )
    model = _direct_text_recognition_model(engine)
    if model is None:
        return regions
    try:
        import cv2
        import numpy as np

        # Read the page whole: cutting it into bands saves GPU memory but loses
        # dialogue and invents letters near the cuts.
        def detect(picture: Image.Image) -> list:
            found = []
            for result in detector.predict(
                np.asarray(picture), limit_type="max",
                limit_side_len=detector_side(picture.width, picture.height, detector_pixels),
            ):
                data = getattr(result, "json", result)
                found.extend(data.get("res", data).get("dt_polys", []))
            return found

        looks = [await asyncio.to_thread(detect, picture) for picture in (processed, plain) if picture is not None]
        gray = np.asarray(original.convert("L"))
        covered = np.zeros(gray.shape, np.uint8)
        for region in regions:
            if is_reliable(region):
                for polygon in source_polygons(region):
                    cv2.fillPoly(covered, [np.rint(np.asarray(polygon)).astype(np.int32)], 1)
        candidates = []
        for polygons in looks:
            # The second look only fills what the first left empty.
            for _, points in candidates:
                cv2.fillPoly(covered, [np.rint(np.asarray(points)).astype(np.int32)], 1)
            seen = []
            for polygon in polygons:
                points = [[float(x) / scale, float(y) / scale] for x, y in polygon]
                x1, y1, x2, y2 = _bounds(points)
                x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(original.width), x2), min(float(original.height), y2)
                if min(x2 - x1, y2 - y1) < MINIMUM_SIDE:
                    continue
                area = covered[int(y1):math.ceil(y2), int(x1):math.ceil(x2)]
                if area.size and float(area.mean()) < 0.5:
                    seen.append(((x1, y1, x2, y2), points))
            candidates += seen
        # Prefer dialogue-sized boxes over the many tiny boxes that patterned
        # backgrounds can produce, keeping the recognizer batch bounded.
        candidates.sort(key=lambda c: (c[0][2] - c[0][0]) * (c[0][3] - c[0][1]), reverse=True)
        candidates = candidates[:MAXIMUM_CANDIDATES]
        if not candidates:
            return regions
        crops, jobs = [], []
        for index, ((x1, y1, x2, y2), _) in enumerate(candidates):
            for source, factor in ((original, 1.0), (processed, scale)):
                crop = source.crop((int(x1 * factor), int(y1 * factor), math.ceil(x2 * factor), math.ceil(y2 * factor)))
                if y2 - y1 > (x2 - x1) * 1.3:
                    crop = crop.transpose(Image.Transpose.ROTATE_90)
                crops.append(np.asarray(crop.convert("RGB")))
                jobs.append((index, None))
            if _is_paper(gray, (x1, y1, x2, y2)):
                glyph = hesitation_glyph(gray, (x1, y1, x2, y2))
                if glyph:
                    letter = original.crop(glyph[0]).convert("RGB")
                    enlarged = letter.resize((letter.width * 2, letter.height * 2), Image.Resampling.LANCZOS)
                    for crop in (letter, enlarged, ImageOps.expand(letter, 14, "white")):
                        crops.append(np.asarray(crop))
                        jobs.append((index, glyph))
        results = await asyncio.to_thread(lambda: list(model(crops)))
    except Exception as error:
        raise MissingTextError("The second detector failed") from error

    best: dict[int, tuple[str, float]] = {}
    fixed: set[int] = set()
    for (index, glyph), result in zip(jobs, results):
        text, confidence = _direct_text_result(result)
        if glyph:
            if (
                confidence >= 0.85 and len(text) == 1 and JAPANESE.search(text)
                and (index not in fixed or confidence > best[index][1])
            ):
                best[index] = (glyph[1] + text + glyph[2], confidence)
                fixed.add(index)
        elif index not in fixed and confidence > best.get(index, ("", 0.0))[1]:
            best[index] = (text, confidence)
    found, rubies = [], []
    for index, (bounds, points) in enumerate(candidates):
        text, confidence = best.get(index, ("", 0.0))
        x1, y1, x2, y2 = bounds
        width, height = x2 - x1, y2 - y1
        letters = len(MEANINGFUL.findall(text))
        vertical = height > width * 1.35 or (letters == 1 and height >= width * 0.75)
        region = OCRRegion(
            id=f"supplement-{index + 1}", source_text=text or "?", confidence=confidence,
            box=Box(x=x1, y=y1, width=width, height=height), polygon=points, source_polygons=[points],
            script_candidate=script_candidate(text), orientation="vertical" if vertical else "horizontal",
            source_font_size=min(width, height),
        )
        paper = _is_paper(gray, bounds)
        if re.fullmatch(r"[ぁ-んァ-ンー]+", text) and confidence < 0.9 and _is_reading_of(region, [*regions, *(
            OCRRegion(id="base", source_text=t, confidence=c, box=Box(x=b[0], y=b[1], width=b[2] - b[0], height=b[3] - b[1]),
                      polygon=[], script_candidate="cjk", orientation="vertical")
            for i, (b, _) in enumerate(candidates) for t, c in [best.get(i, ("", 0.0))] if i != index and c >= 0.9
        )]):
            # Furigana almost as wide as its narrow base line.
            continue
        accepted = index in fixed or accept_reading(text, confidence, paper)
        if not accepted and read_again is not None and is_doubtful(text, confidence):
            accepted = agrees(text, *await read_again((int(x1), int(y1), math.ceil(x2), math.ceil(y2))))
        if accepted:
            found.append(region)
        elif confidence >= 0.7 and re.fullmatch(r"[ぁ-んァ-ンー]+", text):
            rubies.append(region)
    # Unattached furigana is useless as a sentence, but its ink belongs to the
    # neighboring dialogue and must disappear with it.
    bases = [*regions, *found]
    found.extend(ruby for ruby in rubies if any(_is_ruby_annotation(ruby, base) for base in bases))
    if not found:
        return regions

    def replaced(region: OCRRegion) -> bool:
        area = max(1.0, region.box.width * region.box.height)
        if is_reliable(region):
            return False
        for other in found:
            w = min(region.box.x + region.box.width, other.box.x + other.box.width) - max(region.box.x, other.box.x)
            h = min(region.box.y + region.box.height, other.box.y + other.box.height) - max(region.box.y, other.box.y)
            other_area = max(1.0, other.box.width * other.box.height)
            if w > 0 and h > 0 and w * h / min(area, other_area) >= 0.6 and w * h / area >= 0.2:
                return True
        return False

    logger.info("Supplementary OCR recovered %d missing text boxes", len(found))
    return [*(region for region in regions if not replaced(region)), *found]
