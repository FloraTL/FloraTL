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
import statistics
from collections.abc import Awaitable, Callable
from difflib import SequenceMatcher

from PIL import Image, ImageOps

from app.models.schemas import Box, OCRRegion
from app.ocr.dark_panels import EDGE_IN_PANEL, black_panels, fitted, is_on_black, tail
from app.ocr.overlay_background import OverlayBackgroundClassifier
from app.ocr.short_words import read_short_words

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
_KANA_WORD = re.compile(r"[ぁ-んァ-ンー]{2,4}")
MAXIMUM_CANDIDATES = 48
# GPU memory of the detector grows with its input. On 40 comic pages 1.3
# megapixels found the same dialogue as the full 2.28, in 1.8 instead of 3.2 GB,
# so it fits beside the translation model on an 8 GB card. The smaller size is
# for a GPU that other programs share; it missed one short word more.
DETECTOR_PIXELS = 1_300_000
SMALL_DETECTOR_PIXELS = 1_040_000
DETECTOR_MIB = 1450
# The detector is sure of a text from this score on. A place with less is looked at
# again this much larger, with so much around it in its shorter sides. A line that
# was missed in half of its captures went from 0.5 to 0.84 or more in all of them,
# while on 20 pages only 2 of 10 other such places passed.
SURE_SCORE, DOUBTFUL_SCORE = 0.6, 0.3
CLOSER, AROUND = 2.0, 2.0
MOST_DOUBTFUL = 8
# A look at a black panel by itself has to show it this much larger than the page did.
WORTH_A_LOOK = 1.3
# A box of one line is at most so much thicker than its letters. With ruby or a second line it is more.
ONE_LINE = 1.6
# Against the other texts of its panel such a one is ruby, whose box has to fit to be known as that.
THIN = 0.7
# Each of two letters above each other takes at least so much of their length.
LETTER_PART = 0.3


class MissingTextError(RuntimeError):
    """Supplementary detection failed; first-pass regions remain usable."""


def _bounds(points) -> tuple[float, float, float, float]:
    xs, ys = [float(p[0]) for p in points], [float(p[1]) for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _shared(a, b) -> float:
    """How much of the smaller of two boxes lies in the other."""
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / max(1.0, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def _proposals(detector: object, picture: Image.Image, side: int) -> list[tuple[list, float]]:
    """Outlines of text with their scores, the doubtful ones as well."""
    import numpy as np

    found = []
    for result in detector.predict(np.asarray(picture), limit_type="max", limit_side_len=side, box_thresh=DOUBTFUL_SCORE):
        data = getattr(result, "json", result)
        data = data.get("res", data)
        polygons = data.get("dt_polys", [])
        scores = data.get("dt_scores", [])
        found.extend(zip(polygons, map(float, scores) if len(scores) == len(polygons) else [1.0] * len(polygons)))
    return found


def look_closer(detector: object, image: Image.Image, bounds) -> list[list[list[float]]]:
    """The texts the detector is sure of when it sees a doubtful place enlarged."""
    margin = AROUND * min(bounds[2] - bounds[0], bounds[3] - bounds[1])
    left, top = max(0, int(bounds[0] - margin)), max(0, int(bounds[1] - margin))
    right, bottom = min(image.width, math.ceil(bounds[2] + margin)), min(image.height, math.ceil(bounds[3] + margin))
    factor = min(CLOSER, 2048 / max(1, right - left, bottom - top))
    size = max(32, round((right - left) * factor)), max(32, round((bottom - top) * factor))
    picture = image.crop((left, top, right, bottom)).convert("RGB").resize(size, Image.Resampling.LANCZOS)
    across, down = size[0] / (right - left), size[1] / (bottom - top)
    texts = []
    for polygon, score in _proposals(detector, picture, math.ceil(max(size) / 32) * 32):
        points = [[float(x) / across + left, float(y) / down + top] for x, y in polygon]
        if score >= SURE_SCORE and _shared(_bounds(points), bounds) > 0.5:
            texts.append(points)
    return texts


def look_at_panel(detector: object, image: Image.Image, panel, pixels: int) -> list[tuple[tuple, list[list[float]]]]:
    """The texts in a black panel, seen enlarged by itself and within ``pixels``."""
    import numpy as np

    left, top, right, bottom = panel
    width, height = right - left, bottom - top
    factor = min(CLOSER, math.sqrt(pixels / (width * height)), 2048 / max(width, height))
    seen = detector_side(image.width, image.height, pixels) / max(image.width, image.height)
    if factor < seen * WORTH_A_LOOK:
        return []
    size = max(32, round(width * factor)), max(32, round(height * factor))
    picture = image.crop(panel).convert("RGB").resize(size, Image.Resampling.LANCZOS)
    across, down = size[0] / width, size[1] / height
    gray = np.asarray(image.convert("L"))
    found = []
    for polygon, score in _proposals(detector, picture, math.ceil(max(size) / 32) * 32):
        points = [[float(x) / across + left, float(y) / down + top] for x, y in polygon]
        bounds = _bounds(points)
        if score >= SURE_SCORE and is_on_black(gray, bounds, EDGE_IN_PANEL):
            found.append((min(bounds[2] - bounds[0], bounds[3] - bounds[1]), bounds, points))
    texts = []
    usual = statistics.median(thickness for thickness, _, _ in found) if found else 0.0
    for thickness, bounds, points in found:
        if thickness <= usual * THIN:
            x1, y1, x2, y2 = bounds = fitted(gray, bounds)
            points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        if min(bounds[2] - bounds[0], bounds[3] - bounds[1]) >= MINIMUM_SIDE:
            texts.append((bounds, points))
    return texts


def _overlap(a, b) -> float:
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return width * height if width > 0 and height > 0 else 0.0


def _is_under(region: OCRRegion, texts: list) -> bool:
    """Whether most of a region lies in these texts."""
    box = region.box
    place = box.x, box.y, box.x + box.width, box.y + box.height
    return sum(_overlap(place, _bounds(points)) for points in texts) >= max(1.0, box.width * box.height) * 0.5


def _holds_line(line, text) -> bool:
    """Whether ``text`` is all in ``line``, and that is one line and not two."""
    thickness = [min(bounds[2] - bounds[0], bounds[3] - bounds[1]) for bounds in (line, text)]
    return (_overlap(line, text) >= (text[2] - text[0]) * (text[3] - text[1]) * 0.85
            and thickness[0] <= thickness[1] * ONE_LINE)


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


def is_too_unsure(region: OCRRegion) -> bool:
    """Whether the first reader knew so little of a short text that it is thrown away in the end.

    It still tells where a text is, often a sound effect taken for two kanji.
    """
    return (region.confidence < 0.75 and len(MEANINGFUL.findall(region.source_text)) <= 2
            and min(region.box.width, region.box.height) >= 2 * MINIMUM_SIDE)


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


def _is_lone_word(region: OCRRegion, regions: list[OCRRegion]) -> bool:
    """Whether this is a short word with no other text beside it, rather than a line of a dialogue."""
    box = region.box
    if not region.polygon or not _KANA_WORD.fullmatch(region.source_text):
        return False
    near = min(box.width, box.height)
    return not any(
        other is not region and JAPANESE.search(other.source_text)
        and max(box.x, other.box.x) - min(box.x + box.width, other.box.x + other.box.width) < near
        and max(box.y, other.box.y) - min(box.y + box.height, other.box.y + other.box.height) < near
        for other in regions)


def _holds(outer: Box, inner: Box) -> bool:
    x, y = inner.x + inner.width / 2, inner.y + inner.height / 2
    return outer.x <= x <= outer.x + outer.width and outer.y <= y <= outer.y + outer.height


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


def _with_outlying(pixels, lines: list[OCRRegion], small: list[OCRRegion]) -> list[OCRRegion]:
    """Light lines with what has to be erased with them: ruby that could not be read, and the dash below."""
    output = []
    for line in lines:
        box = line.box
        bounds = box.x, box.y, box.x + box.width, box.y + box.height
        if line.orientation == "vertical" and is_on_black(pixels, bounds, EDGE_IN_PANEL):
            pieces = [item.polygon for item in small if _is_reading_of(item, [line])]
            rest = tail(pixels, bounds, len(MEANINGFUL.findall(line.source_text)))
            if rest is not None:
                x1, y1, x2, y2 = rest
                pieces.append([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
            if pieces:
                line = line.model_copy(update={"annotation_polygons": [*line.annotation_polygons, *pieces]})
        output.append(line)
    return output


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


def is_stacked(pixels, box: Box) -> bool:
    """Whether two letters stand one above the other, whatever the shape of their box.

    With its ruby such a word is as wide as it is high.
    """
    import numpy as np

    x1, y1 = max(0, int(box.x)), max(0, int(box.y))
    ink = pixels[y1:math.ceil(box.y + box.height), x1:math.ceil(box.x + box.width)] < 128
    if ink.size == 0:
        return False

    def halves(filled) -> bool:
        """Whether empty lines part the ink in two that are about as long as each other."""
        places = np.flatnonzero(filled)
        if len(places) < 2:
            return False
        first, last = places[0], places[-1]
        gaps = np.flatnonzero(np.diff(places) > 1)
        length = last - first + 1
        return any(min(places[gap] - first + 1, last - places[gap + 1] + 1) >= length * LETTER_PART for gap in gaps)

    return halves(ink.any(axis=1)) and not halves(ink.any(axis=0))


def keep_short_balloon_words(regions: list[OCRRegion], classifier: OverlayBackgroundClassifier, pixels=None) -> list[OCRRegion]:
    """A word of one kanji (``誰?``) or two letters (``俺は``) read surely in a balloon is dialogue, not art."""
    output = []
    for region in regions:
        letters = MEANINGFUL.findall(region.source_text)
        if (
            region.orientation == "horizontal" and region.confidence >= 0.9
            and region.box.width * region.box.height > 900 and region.box.height >= region.box.width * 0.75
            and (len(letters) == 1 and HAN.search(region.source_text)
                 or len(letters) == 2 and pixels is not None and len(JAPANESE.findall(region.source_text)) == 2 and is_stacked(pixels, region.box))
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
    read_words: Callable[[list[tuple[int, int, int, int]]], Awaitable[list[tuple[str, float]]]] | None = None,
    sounds: bool = True,
) -> list[OCRRegion]:
    """``plain`` is ``processed`` without the stronger contrast, for a second look.

    The contrast brings out thin lettering, but also the artwork behind a balloon.
    """
    from app.ocr.background_text import is_sound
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
            return _proposals(detector, picture, detector_side(picture.width, picture.height, detector_pixels))

        looks = [await asyncio.to_thread(detect, picture) for picture in (processed, plain) if picture is not None]
        gray = np.asarray(original.convert("L"))
        covered = np.zeros(gray.shape, np.uint8)
        for region in regions:
            if is_reliable(region):
                for polygon in source_polygons(region):
                    cv2.fillPoly(covered, [np.rint(np.asarray(polygon)).astype(np.int32)], 1)
        candidates, doubtful = [], []

        def is_empty(bounds) -> bool:
            x1, y1, x2, y2 = bounds
            area = covered[int(y1):math.ceil(y2), int(x1):math.ceil(x2)]
            return bool(area.size) and float(area.mean()) < 0.5

        for polygons in looks:
            # The second look only fills what the first left empty.
            for _, points in candidates:
                cv2.fillPoly(covered, [np.rint(np.asarray(points)).astype(np.int32)], 1)
            seen = []
            for polygon, score in polygons:
                points = [[float(x) / scale, float(y) / scale] for x, y in polygon]
                x1, y1, x2, y2 = _bounds(points)
                x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(original.width), x2), min(float(original.height), y2)
                if min(x2 - x1, y2 - y1) < MINIMUM_SIDE:
                    continue
                if is_empty((x1, y1, x2, y2)):
                    (seen if score >= SURE_SCORE else doubtful).append(((x1, y1, x2, y2), points))
            candidates += seen
        # Only a part of a light column on black may have been found. What the closer look
        # finds goes before it, and before what the first pass read there.
        on_black: list[tuple] = []
        known = [_bounds(polygon) for region in regions for polygon in source_polygons(region)]
        for panel in black_panels(gray, [*known, *(bounds for bounds, _ in [*candidates, *doubtful])]):
            on_black += await asyncio.to_thread(look_at_panel, detector, original, panel, detector_pixels)
        read_well = [_bounds(region.polygon) for region in regions if region.polygon and region.confidence >= 0.9]
        on_black = [text for text in on_black if not any(_holds_line(place, text[0]) for place in read_well)]
        if on_black:
            candidates = [place for place in candidates if not any(_shared(place[0], text[0]) > 0.5 for text in on_black)] + on_black
        for _, points in candidates:
            cv2.fillPoly(covered, [np.rint(np.asarray(points)).astype(np.int32)], 1)
        doubtful.sort(key=lambda place: (place[0][2] - place[0][0]) * (place[0][3] - place[0][1]), reverse=True)
        closer = 0
        for bounds, _ in doubtful:
            if closer >= MOST_DOUBTFUL:
                break
            if not is_empty(bounds):
                continue
            closer += 1
            for points in await asyncio.to_thread(look_closer, detector, original, bounds):
                x1, y1, x2, y2 = _bounds(points)
                x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(original.width), x2), min(float(original.height), y2)
                if min(x2 - x1, y2 - y1) >= MINIMUM_SIDE and is_empty((x1, y1, x2, y2)):
                    candidates.append(((x1, y1, x2, y2), points))
                    cv2.fillPoly(covered, [np.rint(np.asarray(points)).astype(np.int32)], 1)
        # Prefer dialogue-sized boxes over the many tiny boxes that patterned
        # backgrounds can produce, keeping the recognizer batch bounded.
        candidates.sort(key=lambda c: (c[0][2] - c[0][0]) * (c[0][3] - c[0][1]), reverse=True)
        candidates = candidates[:MAXIMUM_CANDIDATES]
        unsure = [region for region in regions if is_too_unsure(region)] if read_words is not None else []
        if not candidates and not unsure:
            return regions
        crops, jobs = [], []
        negative = ImageOps.invert(original.convert("RGB")) if on_black else None
        light = {index for index, (_, points) in enumerate(candidates) if any(points is text[1] for text in on_black)}
        for index, ((x1, y1, x2, y2), _) in enumerate(candidates):
            # The reader knows dark letters on paper best.
            for source, factor in ((original, 1.0), (negative, 1.0) if index in light else (processed, scale)):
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
        results = await asyncio.to_thread(lambda: list(model(crops)) if crops else [])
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
    found, rubies, unread, small = [], [], [], []
    # What the first pass took for one wide column may be two of those that were seen closer.
    whole = [region for region in regions if not _is_under(region, [points for _, points in on_black])]
    for index, (bounds, points) in enumerate(candidates):
        text, confidence = best.get(index, ("", 0.0))
        x1, y1, x2, y2 = bounds
        if index in light and read_again is not None and not accept_reading(text, confidence, True):
            # The first reader is rarely sure of a short light word, or sees nothing where the
            # white edges are thick. The second one is.
            second, sure = await read_again((int(x1), int(y1), math.ceil(x2), math.ceil(y2)))
            if sure >= SECOND_CONFIDENCE and len(JAPANESE.findall(second)) >= 2:
                text, confidence = second, sure
                best[index] = second, sure
        width, height = x2 - x1, y2 - y1
        letters = len(MEANINGFUL.findall(text))
        vertical = height > width * 1.35 or (letters == 1 and height >= width * 0.75)
        region = OCRRegion(
            id=f"supplement-{index + 1}", source_text=text or "?", confidence=confidence,
            box=Box(x=x1, y=y1, width=width, height=height), polygon=points, source_polygons=[points],
            script_candidate=script_candidate(text), orientation="vertical" if vertical else "horizontal",
            source_font_size=min(width, height),
        )
        paper = index in light or _is_paper(gray, bounds)
        if re.fullmatch(r"[ぁ-んァ-ンー]+", text) and confidence < 0.9 and _is_reading_of(region, [*whole, *(
            OCRRegion(id="base", source_text=t, confidence=c, box=Box(x=b[0], y=b[1], width=b[2] - b[0], height=b[3] - b[1]),
                      polygon=[], script_candidate="cjk", orientation="vertical")
            for i, (b, _) in enumerate(candidates) for t, c in [best.get(i, ("", 0.0))] if i != index and c >= 0.9
        )]):
            # Furigana almost as wide as its narrow base line.
            if index in light:
                small.append(region)
            continue
        accepted = index in fixed or accept_reading(text, confidence, paper)
        if not accepted and read_again is not None and is_doubtful(text, confidence):
            accepted = agrees(text, *await read_again((int(x1), int(y1), math.ceil(x2), math.ceil(y2))))
        if accepted:
            found.append(region)
        elif confidence >= 0.7 and re.fullmatch(r"[ぁ-んァ-ンー]+", text):
            rubies.append(region)
        else:
            unread.append((bounds, points))
            if index in light:
                small.append(region)
    if on_black:
        found, regions = _with_outlying(gray, found, small), _with_outlying(gray, regions, small)
    # Unattached furigana is useless as a sentence, but its ink belongs to the
    # neighboring dialogue and must disappear with it.
    bases = [*regions, *found]
    attached = [ruby for ruby in rubies if any(_is_ruby_annotation(ruby, base) for base in bases)]
    if read_words is not None:
        # A short word in kana looks like furigana, or like a drawing where it is large. The other reader can tell.
        short = [region for region in found if region.id not in {f"supplement-{index + 1}" for index in fixed}
                 and _is_lone_word(region, [*regions, *found])]
        known = [*short, *(region for region in regions if region in unsure
                           or region.confidence < 0.9 and _is_lone_word(region, [*regions, *found]))]
        unread += [(_bounds(region.polygon), region.polygon) for region in [*known, *(ruby for ruby in rubies if ruby not in attached)]]
        words = await read_short_words(
            unread, original, [*(region for region in regions if region not in known), *(region for region in found if region not in short)], read_words, sounds=sounds) if unread else []
        read = [region for region in known if any(_holds(word.box, region.box) for word in words)]
        # The first reader takes only what looks like a line of text, to which a column found later may belong.
        words = [word.model_copy(update={"stands_alone": is_sound(word.source_text) and not any(
            _holds(word.box, region.box) for region in regions)}) for word in words]
        regions = [region for region in regions if region not in read]
        found = [region for region in found if region not in read] + words
    found += attached
    if not found:
        return regions

    closer_read = [points for _, points in on_black if any(other.polygon == points for other in found)]

    def replaced(region: OCRRegion) -> bool:
        area = max(1.0, region.box.width * region.box.height)
        if _is_under(region, closer_read):
            return True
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
