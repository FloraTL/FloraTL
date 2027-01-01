from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import logging
import math
import re
import time
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    import numpy as np

from app.cache.sqlite_cache import SQLiteCache
from app.models.schemas import Box, OCRPreprocessOptions, OCRRegion, ReadingHint
from app.core.names import find_names, normalize
from app.ocr.joined_lines import cut_joined_lines
from app.ocr.latin_lines import LATIN_ROWS_VERSION, MERGED, is_latin_page, is_unlettered, merge_rows
from app.ocr.letter_size import RUBY_SIZE, absorb_ruby_pieces, with_letter_sizes
from app.ocr.manager import CPU_DETECTOR_PIXELS, CPU_READING_VERSION, OCRModelManager
from app.ocr.name_readings import KANA, plausible, recover_name_readings
from app.ocr.outlines import Outlines
from app.ocr.overlay_background import OverlayBackgroundClassifier
from app.ocr.preprocessing import enhanced_image, preprocess_image, scaled_image
from app.ocr.printed_readings import read_printed_readings
from app.ocr.speech_reader import MIXED_COLUMNS_VERSION, READER_VERSION, PageReading, has_mixed_columns


OCR_PIPELINE_VERSION = "gpu-v6-native-canvas-v19-joined-lines"
# Raise it when lines of Japanese pages are grouped, or missed lettering is searched, differently.
LEFTOVERS_VERSION = 7
SHORT_WORDS_VERSION = 3
PRINTED_READINGS_VERSION = 1
logger = logging.getLogger(__name__)


def script_candidate(text: str) -> str:
    if re.search(r"[가-힣]", text): return "korean"
    if re.search(r"[ぁ-んァ-ン]", text): return "japanese"
    if re.search(r"[一-龯]", text): return "cjk"
    if re.search(r"[А-Яа-я]", text): return "cyrillic"
    if re.search(r"[\u0600-\u06ff]", text): return "arabic"
    if re.search(r"[A-Za-z]", text): return "latin"
    return "unknown"


def _parse_paddle_result(raw: object, scale: float, threshold: float, *, whole_page: bool = False) -> list[OCRRegion]:
    regions: list[OCRRegion] = []
    unlettered: list[OCRRegion] = []
    pages = raw if isinstance(raw, list) else [raw]
    for page in pages:
        data = getattr(page, "json", page)
        if callable(data): data = data()
        if isinstance(data, dict) and "res" in data: data = data["res"]
        texts = data.get("rec_texts", []) if isinstance(data, dict) else []
        scores = data.get("rec_scores", []) if isinstance(data, dict) else []
        polys = data.get("rec_polys", data.get("dt_polys", [])) if isinstance(data, dict) else []
        if texts:
            entries = zip(polys, texts, scores)
        else:
            legacy = page if isinstance(page, list) else []
            if legacy and len(legacy) == 1 and isinstance(legacy[0], list): legacy = legacy[0]
            entries = ((entry[0], entry[1][0], entry[1][1]) for entry in legacy if entry and len(entry) >= 2)
        for polygon, text, score in entries:
            score = float(score)
            clean_text = str(text).strip()
            if score < threshold or not clean_text: continue
            lettered = re.search(r"[A-Za-z가-힣ぁ-んァ-ン一-龯А-Яа-я\u0600-\u06ff\u0e00-\u0e7f\u0900-\u097f]", clean_text)
            if not lettered and not (score >= 0.9 and is_unlettered(clean_text)):
                continue
            points = [[float(p[0]) / scale, float(p[1]) / scale] for p in polygon]
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            width, height = max(xs) - min(xs), max(ys) - min(ys)
            candidate = script_candidate(clean_text)
            # Text detectors can interpret screentone dots and panel borders as
            # tiny Latin glyphs. They create many useless translations and
            # overlays, so discard only clearly microscopic/low-value boxes.
            if width * height < 80 or min(width, height) < 3:
                continue
            if candidate == "latin" and len(re.sub(r"[^A-Za-z0-9]", "", clean_text)) <= 3 and score < 0.8:
                continue
            orientation = "vertical" if height > width * 1.35 else "horizontal"
            (regions if lettered else unlettered).append(OCRRegion(
                id=f"region-{len(regions)+1}" if lettered else f"number-{len(unlettered)+1}",
                source_text=clean_text, confidence=score,
                box=Box(x=min(xs), y=min(ys), width=width, height=height), polygon=points,
                source_polygons=[points],
                script_candidate=candidate, orientation=orientation,
                # Paddle normally returns one horizontal row or one vertical
                # column. Its short edge is therefore the most faithful font
                # size reference available before neighboring rows are merged.
                source_font_size=width if orientation == "vertical" else height))
    # Such a row can be a part of an English sentence.
    return [*regions, *unlettered] if whole_page and is_latin_page(regions) else regions


def source_polygons(region: OCRRegion) -> list[list[list[float]]]:
    if region.source_polygons:
        return region.source_polygons
    if region.polygon:
        return [region.polygon]
    box = region.box
    return [[[box.x, box.y], [box.x + box.width, box.y],
             [box.x + box.width, box.y + box.height], [box.x, box.y + box.height]]]


def _map_region_geometry(
    region: OCRRegion, transform: Callable[[float, float], list[float]],
) -> OCRRegion:
    box = region.box
    corners = [transform(x, y) for x, y in (
        (box.x, box.y), (box.x + box.width, box.y),
        (box.x + box.width, box.y + box.height), (box.x, box.y + box.height),
    )]
    xs, ys = [point[0] for point in corners], [point[1] for point in corners]
    return region.model_copy(update={
        "box": Box(x=min(xs), y=min(ys), width=max(xs) - min(xs), height=max(ys) - min(ys)),
        "polygon": [transform(*point) for point in region.polygon],
        "source_polygons": [[transform(*point) for point in polygon] for polygon in source_polygons(region)],
        "annotation_polygons": [[transform(*point) for point in polygon] for polygon in region.annotation_polygons],
        "reading_hints": [hint.model_copy(update={'polygon': [transform(*point) for point in hint.polygon]}) for hint in region.reading_hints],
    })


def _overlap(start_a: float, size_a: float, start_b: float, size_b: float) -> float:
    return max(0.0, min(start_a + size_a, start_b + size_b) - max(start_a, start_b))


def _should_merge(left: OCRRegion, right: OCRRegion) -> bool:
    a, b = left.box, right.box
    if left.orientation == right.orientation == "vertical":
        vertical_overlap = _overlap(a.y, a.height, b.y, b.height)
        overlap_ratio = vertical_overlap / max(1.0, min(a.height, b.height))
        horizontal_gap = max(0.0, max(a.x, b.x) - min(a.x + a.width, b.x + b.width))
        top_delta = abs(a.y - b.y)
        aligned_tops = top_delta <= max(24.0, min(a.height, b.height) * 0.4)
        left_font = left.source_font_size or min(a.width, a.height)
        right_font = right.source_font_size or min(b.width, b.height)
        return (
            aligned_tops
            and overlap_ratio >= 0.35
            # Columns inside one balloon are normally close or overlap once
            # ruby is included. A much wider allowance can bridge the border
            # between two neighboring narration boxes through a recovered
            # middle column.
            and horizontal_gap <= max(24.0, max(left_font, right_font) * 0.75)
        )
    if left.orientation == right.orientation == "horizontal":
        horizontal_overlap = _overlap(a.x, a.width, b.x, b.width)
        overlap_ratio = horizontal_overlap / max(1.0, min(a.width, b.width))
        vertical_overlap = _overlap(a.y, a.height, b.y, b.height)
        # Separate chat bubbles in the sample are only a few pixels apart.
        # Rows belonging to the same bubble overlap because Paddle polygons
        # include the full glyph height, so a real overlap is a safer boundary.
        vertical_overlap_ratio = vertical_overlap / max(1.0, min(a.height, b.height))
        return overlap_ratio >= 0.3 and vertical_overlap_ratio >= 0.25
    return False


def _is_ruby_annotation(candidate: OCRRegion, base: OCRRegion) -> bool:
    if candidate.orientation != base.orientation:
        return False
    if candidate.letter_size and base.letter_size and candidate.letter_size > RUBY_SIZE * base.letter_size:
        # Measured letters tell a short line of dialogue from ruby; a narrow box does not.
        return False
    # The base may already be several merged lines. Furigana is small relative
    # to one line, not to the whole balloon; comparing with the balloon made
    # full-size kana lines beside it disappear as if they were ruby.
    if candidate.orientation == 'horizontal':
        a, b = candidate.box, base.box
        line = min(b.height, base.source_font_size or b.height)
        return (
            bool(re.fullmatch(r'[ぁ-んァ-ンー]+', candidate.source_text))
            and bool(re.search(r'[一-龯]', base.source_text))
            and a.height <= line*.6 and a.width*a.height <= b.width*b.height*.35
            and a.y+a.height <= b.y+b.height*.2
            and 0 <= b.y-(a.y+a.height) <= max(8,b.height*.35)
            and _overlap(a.x,a.width,b.x,b.width)/max(1,a.width) >= .7
        )
    if not re.search(r"[一-龯]", base.source_text) or re.search(r"[一-龯]", candidate.source_text):
        return False
    candidate_text = re.sub(r"[^A-Za-zぁ-んァ-ン]", "", candidate.source_text)
    if not candidate_text:
        return False
    candidate_area = candidate.box.width * candidate.box.height
    base_area = base.box.width * base.box.height
    line = min(base.box.width, base.source_font_size or base.box.width)
    if candidate_area > base_area * 0.35 or candidate.box.width > line * 0.6:
        return False
    vertical_overlap = _overlap(candidate.box.y, candidate.box.height, base.box.y, base.box.height)
    if vertical_overlap / max(1.0, candidate.box.height) < 0.7:
        return False
    horizontal_gap = max(
        0.0,
        max(candidate.box.x, base.box.x)
        - min(candidate.box.x + candidate.box.width, base.box.x + base.box.width),
    )
    return horizontal_gap <= max(8.0, line * 0.35)


def _covers_ruby(region: OCRRegion, polygon: list[list[float]]) -> bool:
    """Whether the region is (a misread part of) the ruby outlined by ``polygon``."""
    if len(region.source_text) > 2 and not KANA.fullmatch(region.source_text):
        return False
    xs, ys = [point[0] for point in polygon], [point[1] for point in polygon]
    width, height = max(xs) - min(xs), max(ys) - min(ys)
    box = region.box
    shared = _overlap(box.x, box.width, min(xs), width) * _overlap(box.y, box.height, min(ys), height)
    return shared >= .6 * min(box.width * box.height, max(1.0, width * height))


def _annotated_name(candidate: OCRRegion, base: OCRRegion) -> str | None:
    """The name beside which the ruby ``candidate`` is printed."""
    vertical = base.orientation == "vertical"
    start, size = (base.box.y, base.box.height) if vertical else (base.box.x, base.box.width)
    place, length = (candidate.box.y, candidate.box.height) if vertical else (candidate.box.x, candidate.box.width)
    advance = size / max(1, len(base.source_text))
    for name, first, last in find_names(base.source_text):
        if (_overlap(place, length, start + first * advance, (last - first) * advance) >= .6 * length
                and plausible(name, candidate.source_text)):
            return name
    return None


def _remove_ruby_annotations(regions: list[OCRRegion]) -> list[OCRRegion]:
    hints: dict[int, list[ReadingHint]] = {}
    annotations: dict[int, list[list[list[float]]]] = {}
    removed: set[int] = set()
    for index, region in enumerate(regions):
        # Ruby already found beside a name is ruby at any size.
        owners = [i for i, other in enumerate(regions) if i != index and any(
            _covers_ruby(region, hint.polygon) for hint in other.reading_hints if hint.polygon)]
        owners = owners or [i for i, other in enumerate(regions) if i != index and _is_ruby_annotation(region, other)]
        if not owners:
            continue
        owner = min(owners, key=lambda i: abs(regions[i].box.x - region.box.x))
        name = _annotated_name(region, regions[owner]) if len(owners) == 1 else None
        if name:
            hints.setdefault(owner, []).append(ReadingHint(base_text=name, reading=region.source_text, confidence=region.confidence, polygon=region.polygon))
        annotations.setdefault(owner, []).extend([*source_polygons(region), *region.annotation_polygons])
        removed.add(index)
    # Furigana does not belong in the translation, but its ink must disappear
    # with the corresponding dialogue instead of being left beside it.
    return [region.model_copy(update={
        "annotation_polygons": [*region.annotation_polygons, *annotations.get(index, [])],
        "reading_hints": [*region.reading_hints, *hints.get(index, [])],
    }) for index, region in enumerate(regions) if index not in removed]


def _is_multiline_horizontal_candidate(region: OCRRegion) -> bool:
    box = region.box
    meaningful = re.sub(r"[^A-Za-z0-9가-힣ぁ-んァ-ン一-龯]", "", region.source_text)
    aspect = box.height / max(1.0, box.width)
    character_width = box.width / max(1, len(meaningful))
    return (
        region.orientation == "horizontal"
        and box.width >= 100
        and box.height >= 32
        and 0.2 <= aspect <= 0.65
        and region.confidence < 0.8
        and character_width >= 7
    )


def _region_intersection(left: OCRRegion, right: OCRRegion) -> float:
    return _overlap(left.box.x, left.box.width, right.box.x, right.box.width) * _overlap(
        left.box.y,
        left.box.height,
        right.box.y,
        right.box.height,
    )


def _direct_text_recognition_model(engine: object) -> object | None:
    pipeline = getattr(engine, "paddlex_pipeline", None)
    return getattr(pipeline, "text_rec_model", None)


def _direct_text_result(result: object) -> tuple[str, float]:
    data = getattr(result, "json", result)
    if callable(data):
        data = data()
    if isinstance(data, dict) and "res" in data:
        data = data["res"]
    if not isinstance(data, dict):
        return "", 0.0
    text = data.get("rec_text", "")
    if isinstance(text, (list, tuple)):
        text = text[0] if text else ""
    try:
        confidence = float(data.get("rec_score", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    return str(text).strip(), confidence


async def _refine_vertical_furigana_regions(
    engine: object,
    original: Image.Image,
    regions: list[OCRRegion],
) -> list[OCRRegion]:
    """Re-read a wide, short vertical line without its right-side furigana.

    Paddle can detect the base glyphs and ruby as one wide polygon. Japanese
    ruby is printed to the right of a vertical base column, so recognizing the
    left/main portion recovers cases such as ``怖い`` and ``明日`` without a
    second full-page OCR pass.
    """
    model = _direct_text_recognition_model(engine)
    if model is None:
        return regions
    classifier = OverlayBackgroundClassifier(original)
    candidates: list[tuple[int, Box, Image.Image]] = []
    for index, region in enumerate(regions):
        meaningful = re.sub(r"[^A-Za-z0-9가-힣ぁ-んァ-ン一-龯]", "", region.source_text)
        box = region.box
        if (
            region.orientation != "vertical"
            or region.confidence >= 0.78
            or box.width < 50
            or len(meaningful) > 3
            or classifier.classify(box) != "white"
        ):
            continue
        left = max(0, math.floor(box.x + box.width * 0.10))
        right = min(original.width, math.ceil(left + box.width * 0.62))
        padding_y = max(4, math.ceil(box.height * 0.08))
        top = max(0, math.floor(box.y) - padding_y)
        bottom = min(original.height, math.ceil(box.y + box.height) + padding_y)
        if right - left < 18 or bottom - top < 28:
            continue
        crop = original.crop((left, top, right, bottom)).transpose(Image.Transpose.ROTATE_90)
        candidates.append((index, Box(x=left, y=box.y, width=right - left, height=box.height), crop))
    if not candidates:
        return regions
    try:
        import numpy as np

        inputs = [np.asarray(crop) for _, _, crop in candidates]
        raw_results = await asyncio.to_thread(lambda: list(model(inputs)))
    except (ImportError, AttributeError, TypeError, RuntimeError, ValueError):
        logger.exception("Could not run selective furigana OCR refinement")
        return regions
    output = list(regions)
    for (index, main_box, _), raw_result in zip(candidates, raw_results):
        text, confidence = _direct_text_result(raw_result)
        old = regions[index]
        old_meaningful = re.sub(r"[^A-Za-z0-9가-힣ぁ-んァ-ン一-龯]", "", old.source_text)
        new_meaningful = re.sub(r"[^A-Za-z0-9가-힣ぁ-んァ-ン一-龯]", "", text)
        if not new_meaningful or confidence < 0.60 or len(new_meaningful) < len(old_meaningful):
            continue
        improved = (
            len(new_meaningful) > len(old_meaningful)
            or confidence >= old.confidence + 0.08
            or len(re.findall(r"[一-龯]", new_meaningful)) > len(re.findall(r"[一-龯]", old_meaningful))
        )
        if not improved:
            continue
        main_polygon = [[main_box.x, main_box.y], [main_box.x + main_box.width, main_box.y],
                        [main_box.x + main_box.width, main_box.y + main_box.height],
                        [main_box.x, main_box.y + main_box.height]]
        output[index] = old.model_copy(update={
            "source_text": text,
            "confidence": confidence,
            "box": main_box,
            "polygon": main_polygon,
            "source_polygons": [main_polygon],
            # The original polygon still owns the ruby ink so the restoration
            # removes it, while only the narrow main column controls layout.
            "annotation_polygons": [*old.annotation_polygons, *source_polygons(old)],
            "script_candidate": script_candidate(text),
            "source_font_size": main_box.width,
        })
    return output


def _polygon_bounds(polygon: list[list[float]]) -> tuple[float, float, float, float] | None:
    if len(polygon) < 3:
        return None
    xs = [float(point[0]) for point in polygon]
    ys = [float(point[1]) for point in polygon]
    if not all(math.isfinite(value) for value in [*xs, *ys]):
        return None
    return min(xs), min(ys), max(xs), max(ys)


async def _recover_missing_balloon_columns(
    engine: object,
    original: Image.Image,
    regions: list[OCRRegion],
) -> list[OCRRegion]:
    """Recognize a whole vertical dialogue column missed inside a balloon."""
    model = _direct_text_recognition_model(engine)
    if model is None or not regions:
        return regions
    # This import is intentionally local: text replacement reuses geometry
    # helpers from this module, while this OCR-only recovery reuses its proven
    # bounded-balloon ink ownership pass.
    from app.ocr.text_replacement import complete_balloon_ink

    classifier = OverlayBackgroundClassifier(original)
    completed = complete_balloon_ink(regions, classifier)
    candidates: list[dict[str, object]] = []
    for owner_index, (original_region, completed_region) in enumerate(zip(regions, completed)):
        if original_region.orientation != "vertical":
            continue
        additions = completed_region.annotation_polygons[len(original_region.annotation_polygons):]
        if not additions:
            continue
        font = float(original_region.source_font_size or min(original_region.box.width, original_region.box.height))
        if not 8 <= font <= 96:
            continue
        bounds = [_polygon_bounds(polygon) for polygon in additions]
        entries = [(index, polygon, bound) for index, (polygon, bound) in enumerate(zip(additions, bounds)) if bound]
        for side in ("left", "right"):
            if side == "right":
                threshold = original_region.box.x + original_region.box.width + font * 0.10
                side_entries = [entry for entry in entries if (entry[2][0] + entry[2][2]) / 2 >= threshold]
            else:
                threshold = original_region.box.x - font * 0.10
                side_entries = [entry for entry in entries if (entry[2][0] + entry[2][2]) / 2 <= threshold]
            clusters: list[list[tuple[int, list[list[float]], tuple[float, float, float, float]]]] = []
            for entry in sorted(side_entries, key=lambda item: (item[2][0] + item[2][2]) / 2):
                center = (entry[2][0] + entry[2][2]) / 2
                matching = next((cluster for cluster in clusters if abs(
                    center - sum((item[2][0] + item[2][2]) / 2 for item in cluster) / len(cluster)
                ) <= font * 0.55), None)
                if matching is None:
                    clusters.append([entry])
                else:
                    matching.append(entry)
            for cluster in clusters:
                left = min(item[2][0] for item in cluster)
                top = min(item[2][1] for item in cluster)
                right = max(item[2][2] for item in cluster)
                bottom = max(item[2][3] for item in cluster)
                large_components = sum(
                    max(bound[2] - bound[0], bound[3] - bound[1]) >= font * 0.45
                    and (bound[2] - bound[0]) * (bound[3] - bound[1]) >= font * font * 0.05
                    for _, _, bound in cluster
                )
                if large_components < 2 or bottom - top < font * 1.8 or right - left > font * 1.6:
                    continue
                candidates.append({
                    "owner_index": owner_index,
                    "selections": {owner_index: {item[0] for item in cluster}},
                    "polygons": [item[1] for item in cluster],
                    "bounds": (left, top, right, bottom),
                    "font": font,
                })
    if not candidates:
        return regions
    # A connected white component can serve two touching narration boxes. Its
    # missed column components may therefore be divided between two nearest
    # OCR owners. Recombine candidates that occupy the same physical column
    # before recognition, while keeping horizontally adjacent columns apart.
    consolidated: list[dict[str, object]] = []
    for candidate in candidates:
        left, top, right, bottom = candidate["bounds"]
        width, height = right - left, bottom - top
        matching = None
        for existing in consolidated:
            other_left, other_top, other_right, other_bottom = existing["bounds"]
            horizontal_overlap = max(0.0, min(right, other_right) - max(left, other_left))
            vertical_overlap = max(0.0, min(bottom, other_bottom) - max(top, other_top))
            if (
                horizontal_overlap / max(1.0, min(width, other_right - other_left)) >= 0.65
                and vertical_overlap / max(1.0, min(height, other_bottom - other_top)) >= 0.20
            ):
                matching = existing
                break
        if matching is None:
            consolidated.append(candidate)
            continue
        other_left, other_top, other_right, other_bottom = matching["bounds"]
        matching["bounds"] = (
            min(left, other_left),
            min(top, other_top),
            max(right, other_right),
            max(bottom, other_bottom),
        )
        matching["polygons"].extend(candidate["polygons"])
        for owner_index, indices in candidate["selections"].items():
            matching["selections"].setdefault(owner_index, set()).update(indices)
        matching["font"] = min(float(matching["font"]), float(candidate["font"]))
    candidates = consolidated
    for candidate in candidates:
        left, top, right, bottom = candidate["bounds"]
        # The component bounds include base glyphs and smaller ruby on the
        # right. Crop relative to this one column's actual width so an
        # adjacent column cannot enter recognition.
        column_width = right - left
        crop_left = max(0, math.floor(left - column_width * 0.28))
        crop_right = min(original.width, math.ceil(right - column_width * 0.12))
        vertical_padding = max(5.0, column_width * 0.45)
        crop_top = max(0, math.floor(top - vertical_padding))
        crop_bottom = min(original.height, math.ceil(bottom + vertical_padding))
        if crop_right - crop_left < 16 or crop_bottom - crop_top < 32:
            candidate["crop"] = None
            continue
        candidate["crop"] = original.crop((crop_left, crop_top, crop_right, crop_bottom)).transpose(
            Image.Transpose.ROTATE_90
        )
    candidates = [candidate for candidate in candidates if candidate.get("crop") is not None]
    if not candidates:
        return regions
    try:
        import numpy as np

        raw_results = await asyncio.to_thread(
            lambda: list(model([np.asarray(candidate["crop"]) for candidate in candidates]))
        )
    except (ImportError, AttributeError, TypeError, RuntimeError, ValueError):
        logger.exception("Could not run missing balloon-column OCR recovery")
        return regions
    accepted: list[tuple[dict[str, object], str, float]] = []
    accepted_per_owner: dict[int, int] = {}
    for candidate, raw_result in zip(candidates, raw_results):
        text, confidence = _direct_text_result(raw_result)
        meaningful = re.sub(r"[^A-Za-z0-9가-힣ぁ-んァ-ン一-龯]", "", text)
        owner_index = int(candidate["owner_index"])
        if (
            accepted_per_owner.get(owner_index, 0) >= 3
            or confidence < 0.72
            or len(meaningful) < 3
            or not re.search(r"[ぁ-んァ-ン一-龯]", meaningful)
        ):
            continue
        accepted.append((candidate, text, confidence))
        accepted_per_owner[owner_index] = accepted_per_owner.get(owner_index, 0) + 1
    if not accepted:
        return regions
    output = list(regions)
    recovered: list[OCRRegion] = []
    selected_by_owner: dict[int, set[int]] = {}
    for candidate, _, _ in accepted:
        for owner_index, indices in candidate["selections"].items():
            selected_by_owner.setdefault(int(owner_index), set()).update(indices)
    for owner_index, selected in selected_by_owner.items():
        completed_region = completed[owner_index]
        base_count = len(regions[owner_index].annotation_polygons)
        kept_annotations = [
            polygon
            for index, polygon in enumerate(completed_region.annotation_polygons)
            if index < base_count or index - base_count not in selected
        ]
        output[owner_index] = regions[owner_index].model_copy(update={
            "annotation_polygons": kept_annotations,
        })
    for number, (candidate, text, confidence) in enumerate(accepted, 1):
        owner_index = int(candidate["owner_index"])
        left, top, right, bottom = candidate["bounds"]
        polygons = candidate["polygons"]
        recovered.append(OCRRegion(
            id=f"recovered-balloon-{number}",
            source_text=text,
            confidence=confidence,
            box=Box(x=left, y=top, width=right - left, height=bottom - top),
            polygon=[],
            source_polygons=polygons,
            annotation_polygons=[],
            script_candidate=script_candidate(text),
            orientation="vertical",
            source_font_size=max(8.0, min(float(candidate["font"]), right - left)),
        ))
        owners = sorted(int(index) for index in candidate["selections"])
        logger.info(
            "Recovered missing balloon column: owner=%s box=(%.1f,%.1f,%.1f,%.1f) text=%s confidence=%.3f",
            " | ".join(regions[index].source_text for index in owners),
            left,
            top,
            right - left,
            bottom - top,
            text,
            confidence,
        )
    return [*output, *recovered]


async def _refine_multiline_horizontal_regions(
    engine: object,
    processed: Image.Image,
    regions: list[OCRRegion],
    scale: float,
    threshold: float,
) -> list[OCRRegion]:
    """Re-detect only suspicious multi-line horizontal boxes on a tight crop."""
    candidates = [region for region in regions if _is_multiline_horizontal_candidate(region)][:3]
    if not candidates:
        return regions
    replacements: dict[str, OCRRegion] = {}
    for candidate in candidates:
        box = candidate.box
        padding_x = max(8.0, box.width * 0.1)
        padding_y = max(4.0, box.height * 0.12)
        left = max(0, math.floor((box.x - padding_x) * scale))
        top = max(0, math.floor((box.y - padding_y) * scale))
        right = min(processed.width, math.ceil((box.x + box.width + padding_x) * scale))
        bottom = min(processed.height, math.ceil((box.y + box.height + padding_y) * scale))
        if right - left < 16 or bottom - top < 16:
            continue
        crop = processed.crop((left, top, right, bottom))
        try:
            import numpy as np

            engine_input = np.asarray(crop)
        except ImportError:
            engine_input = crop
        if hasattr(engine, "predict"):
            raw = await asyncio.to_thread(lambda: list(engine.predict(engine_input)))
        else:
            raw = await asyncio.to_thread(engine.ocr, engine_input, cls=True)
        local_regions = _parse_paddle_result(raw, scale, threshold)
        offset_x, offset_y = left / scale, top / scale
        mapped = [_map_region_geometry(region, lambda x, y: [x + offset_x, y + offset_y])
                  for region in local_regions]
        refined_groups = [
            region
            for region in _merge_lines(mapped)
            if region.orientation == "horizontal" and _region_intersection(candidate, region) > 0
        ]
        if not refined_groups:
            continue
        refined = max(
            refined_groups,
            key=lambda region: (
                _region_intersection(candidate, region),
                len(region.source_text),
                region.confidence,
            ),
        )
        old_length = len(re.sub(r"\s+", "", candidate.source_text))
        new_length = len(re.sub(r"\s+", "", refined.source_text))
        candidate_area = max(1.0, candidate.box.width * candidate.box.height)
        overlap_ratio = _region_intersection(candidate, refined) / candidate_area
        if (
            new_length >= old_length + max(3, math.ceil(old_length * 0.25))
            and refined.confidence >= candidate.confidence - 0.05
            and overlap_ratio >= 0.3
        ):
            replacements[candidate.id] = refined
    output = [replacements.get(region.id, region) for region in regions]
    return [region.model_copy(update={"id": f"region-{index}"}) for index, region in enumerate(output, 1)]


def _horizontal_overlap_ratio(left: OCRRegion, right: OCRRegion) -> float:
    return _overlap(left.box.x, left.box.width, right.box.x, right.box.width) / max(
        1.0, min(left.box.width, right.box.width)
    )


async def _recover_horizontal_cluster_gaps(
    engine: object,
    original: Image.Image,
    regions: list[OCRRegion],
    options: OCRPreprocessOptions,
) -> list[OCRRegion]:
    """Re-scan only suspicious missing rows in dense horizontal text clusters.

    A 1.5x first pass is substantially faster on CPU, but can skip one small
    chat/speech row between several aligned rows. The surrounding detections
    provide a reliable signal: re-run just the empty strip from the original
    image at 2x instead of re-running the complete page.
    """
    merged = [
        region
        for region in merge_manga_regions(regions)
        if region.orientation == "horizontal"
        and region.box.width >= 70
        and len(re.sub(r"\s+", "", region.source_text)) >= 3
    ]
    clusters: list[list[OCRRegion]] = []
    for region in sorted(merged, key=lambda item: item.box.y):
        matching = next(
            (
                cluster
                for cluster in clusters
                if any(
                    _horizontal_overlap_ratio(region, member) >= 0.55
                    and abs(
                        (region.box.y + region.box.height / 2)
                        - (member.box.y + member.box.height / 2)
                    )
                    <= 260
                    for member in cluster
                )
            ),
            None,
        )
        if matching is None:
            clusters.append([region])
        else:
            matching.append(region)

    recovered: list[OCRRegion] = []
    for cluster in (items for items in clusters if len(items) >= 3):
        ordered = sorted(cluster, key=lambda item: item.box.y)
        for previous, following in zip(ordered, ordered[1:]):
            gap_top = previous.box.y + previous.box.height
            gap_bottom = following.box.y
            gap = gap_bottom - gap_top
            if not max(28.0, max(previous.box.height, following.box.height) * 0.75) <= gap <= 100.0:
                continue
            padding_x = max(8.0, min(previous.box.width, following.box.width) * 0.08)
            left = max(0, math.floor(min(previous.box.x, following.box.x) - padding_x))
            right = min(
                original.width,
                math.ceil(
                    max(
                        previous.box.x + previous.box.width,
                        following.box.x + following.box.width,
                    )
                    + padding_x
                ),
            )
            top = max(0, math.floor(gap_top - 8))
            bottom = min(original.height, math.ceil(gap_bottom + 8))
            if right - left < 32 or bottom - top < 20:
                continue
            crop_options = options.model_copy(update={"scale": 2.0})
            crop, crop_scale = preprocess_image(original.crop((left, top, right, bottom)), crop_options)
            try:
                import numpy as np

                engine_input = np.asarray(crop)
            except ImportError:
                engine_input = crop
            if hasattr(engine, "predict"):
                raw = await asyncio.to_thread(lambda: list(engine.predict(engine_input)))
            else:
                raw = await asyncio.to_thread(engine.ocr, engine_input, cls=options.orientation)
            local = _merge_lines(
                _parse_paddle_result(raw, crop_scale, options.min_confidence)
            )
            for candidate in local:
                center_y = top + candidate.box.y + candidate.box.height / 2
                meaningful = re.sub(
                    r"[^A-Za-z0-9가-힣ぁ-んァ-ン一-龯]", "", candidate.source_text
                )
                if (
                    candidate.orientation != "horizontal"
                    or len(meaningful) < 3
                    or not gap_top + 2 <= center_y <= gap_bottom - 2
                ):
                    continue
                recovered.append(_map_region_geometry(candidate, lambda x, y: [x + left, y + top]))
            if len(recovered) >= 2:
                return [*regions, *recovered]
    return [*regions, *recovered]


async def _recover_vertical_text_near_large_effect_fragments(
    engine: object,
    original: Image.Image,
    regions: list[OCRRegion],
    options: OCRPreprocessOptions,
) -> list[OCRRegion]:
    """Recover a long vertical line misdetected as a large 1–2 glyph effect.

    Patterned manga backgrounds can make Paddle detect only a blocky fragment
    beside a real vertical dialogue column. A narrow neighborhood rotated into
    the recognizer's natural horizontal direction recovers the text in one
    small pass without rotating the complete page.
    """
    if is_latin_page(regions):
        return regions
    suspicious = sorted(
        (
            region
            for region in regions
            if region.orientation == "horizontal"
            and len(
                re.sub(
                    r"[^A-Za-z0-9가-힣ぁ-んァ-ン一-龯]",
                    "",
                    region.source_text,
                )
            )
            <= 2
            and region.box.width >= 28
            and region.box.height >= 28
            and region.box.width * region.box.height >= 1_000
            and region.box.y >= original.height * 0.45
        ),
        key=lambda region: region.box.width * region.box.height,
        reverse=True,
    )
    selected: list[OCRRegion] = []
    for candidate in suspicious:
        if any(
            abs(
                (candidate.box.x + candidate.box.width / 2)
                - (other.box.x + other.box.width / 2)
            )
            < 100
            and abs(
                (candidate.box.y + candidate.box.height / 2)
                - (other.box.y + other.box.height / 2)
            )
            < 120
            for other in selected
        ):
            continue
        selected.append(candidate)
        if len(selected) >= 2:
            break

    recovered: list[OCRRegion] = []
    for candidate in selected:
        box = candidate.box
        compact_fragment = box.width < 50 and box.height < 50
        left_padding = box.width * 4.25 if compact_fragment else max(80.0, box.width * 1.2)
        right_padding = 0.0 if compact_fragment else max(15.0, box.width * 0.2)
        top_padding = box.height * (17 / 3) if compact_fragment else max(165.0, box.height * 2.1)
        bottom_padding = box.height * (5 / 3) if compact_fragment else max(55.0, box.height * 0.7)
        left = max(0, math.floor(box.x - left_padding))
        right = min(
            original.width,
            math.ceil(box.x + box.width + right_padding),
        )
        top = max(0, math.floor(box.y - top_padding))
        bottom = min(
            original.height,
            math.ceil(box.y + box.height + bottom_padding),
        )
        if right - left < 80 or bottom - top < 140:
            continue
        source_crop = original.crop((left, top, right, bottom))
        rotated = source_crop.transpose(Image.Transpose.ROTATE_90)
        crop_options = options.model_copy(update={"scale": 2.0})
        processed, crop_scale = preprocess_image(rotated, crop_options)
        try:
            import numpy as np

            engine_input = np.asarray(processed)
        except ImportError:
            engine_input = processed
        if hasattr(engine, "predict"):
            raw = await asyncio.to_thread(lambda: list(engine.predict(engine_input)))
        else:
            raw = await asyncio.to_thread(engine.ocr, engine_input, cls=options.orientation)
        local = _merge_lines(
            _parse_paddle_result(raw, crop_scale, options.min_confidence)
        )
        crop_width = source_crop.width
        for region in local:
            meaningful = re.sub(
                r"[^A-Za-z0-9가-힣ぁ-んァ-ン一-龯]", "", region.source_text
            )
            kana_count = len(re.findall(r"[ぁ-んァ-ン]", meaningful))
            if (
                region.orientation != "horizontal"
                or len(meaningful) < 5
                or kana_count < 3
                or region.confidence < 0.55
            ):
                continue
            mapped = _map_region_geometry(region, lambda x, y: [left + crop_width - y, top + x])
            mapped.orientation = "vertical"
            if any(
                existing.orientation == "vertical"
                and _region_intersection(existing, mapped)
                / max(1.0, mapped.box.width * mapped.box.height)
                >= 0.45
                for existing in [*regions, *recovered]
            ):
                continue
            recovered.append(mapped)
    return [*regions, *recovered]


def _reading_place(region: OCRRegion) -> tuple[float, float]:
    """Columns from right to left, rows from top to bottom."""
    box = region.box
    return (-box.x - box.width, box.y) if region.orientation == "vertical" else (box.y, box.x)


def _columns_apart(lines: list[OCRRegion]) -> set[tuple[int, int]]:
    """Pairs of columns that look alike but belong to two balloons side by side.

    A long column may start lower than another one and still be of its balloon. Not so
    when the column between them belongs to one side only, and the other side has a
    neighbour of its own that starts closer to its height.
    """
    columns = [index for index, line in enumerate(lines) if line.orientation == "vertical"]
    joins = {(a, b) for a in columns for b in columns if a != b and _should_merge(lines[a], lines[b])}
    middle = {index: lines[index].box.x + lines[index].box.width / 2 for index in columns}
    top = {index: lines[index].box.y for index in columns}
    apart = set()
    for one, other in joins:
        between = [index for index in columns if min(middle[one], middle[other]) < middle[index] < max(middle[one], middle[other])]
        # The columns that only the one side takes in.
        own = [index for index in between if (one, index) in joins and (index, other) not in joins]
        if own and any(
            index not in between and index != one and (one, index) not in joins
            and abs(top[index] - top[other]) < abs(top[one] - top[other])
            and not any((index, inner) in joins for inner in own)
            for index in columns if (other, index) in joins
        ):
            apart.add((min(one, other), max(one, other)))
    return apart


def _group_span_is_valid(group: list[OCRRegion]) -> bool:
    if not group or any(region.orientation != group[0].orientation for region in group):
        return False
    if group[0].orientation == "vertical":
        left = min(item.box.x for item in group)
        right = max(item.box.x + item.box.width for item in group)
        widest = max(item.box.width for item in group)
        return right - left <= max(180.0, widest * 4.0)
    top = min(item.box.y for item in group)
    bottom = max(item.box.y + item.box.height for item in group)
    tallest = max(item.box.height for item in group)
    return bottom - top <= max(120.0, tallest * 4.0)


def _is_dark(region: OCRRegion, pixels: np.ndarray) -> bool:
    import numpy as np

    box = region.box
    area = pixels[max(0, int(box.y)):math.ceil(box.y + box.height), max(0, int(box.x)):math.ceil(box.x + box.width)]
    return bool(area.size) and float(np.median(area)) < 105


def _has_artwork_separator(left: OCRRegion, right: OCRRegion, pixels: np.ndarray) -> bool:
    """Do not join nearby dialogue across a panel or narration-box border."""
    import cv2
    import numpy as np

    a, b = left.box, right.box
    vertical = left.orientation == "vertical"
    if vertical:
        x1, x2 = min(a.x + a.width, b.x + b.width), max(a.x, b.x)
        y1, y2 = max(a.y, b.y), min(a.y + a.height, b.y + b.height)
    else:
        x1, x2 = max(a.x, b.x), min(a.x + a.width, b.x + b.width)
        y1, y2 = min(a.y + a.height, b.y + b.height), max(a.y, b.y)
    height, width = pixels.shape
    x1, y1 = max(0, math.ceil(x1)), max(0, math.ceil(y1))
    x2, y2 = min(width, math.floor(x2)), min(height, math.floor(y2))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return False
    gap = pixels[y1:y2, x1:x2]
    if all(_is_dark(region, pixels) for region in (left, right)):
        # Light letters on black, where the ground itself would be the border.
        gap = 255 - gap
    if not vertical:
        gap = gap.T
    if gap.shape[0] < 8:
        return False
    _, _, components, _ = cv2.connectedComponentsWithStats(np.uint8(gap < 150), connectivity=8)
    return any(top <= gap.shape[0] * 0.15 and top + component_height >= gap.shape[0] * 0.85
               for _, top, _, component_height, _ in components[1:])


def _lines_of(region: OCRRegion) -> list[OCRRegion]:
    if len(region.source_polygons) < 2:
        return [region]
    return [region.model_copy(update={"box": Box(x=left, y=top, width=right - left, height=bottom - top), "source_polygons": [polygon]})
            for polygon in region.source_polygons if (bounds := _polygon_bounds(polygon))
            for left, top, right, bottom in (bounds,)]


def _is_long(line: OCRRegion) -> bool:
    return max(line.box.width, line.box.height) >= 2 * min(line.box.width, line.box.height)


def _distance(left: OCRRegion, right: OCRRegion) -> float:
    """Columns of one balloon start at nearly the same height, side by side."""
    a, b = left.box, right.box
    if left.orientation == "vertical":
        return abs(a.y - b.y) + max(0.0, max(a.x, b.x) - min(a.x + a.width, b.x + b.width))
    return abs(a.y - b.y)


def _group_lines(lines: list[OCRRegion], pixels: np.ndarray | None) -> list[list[OCRRegion]]:
    """Lines that belong together, the closest ones first, so that a balloon is whole before its neighbour reaches it."""
    # What was joined before is judged by its lines again: whole balloons look alike sooner than their columns.
    singles, inside = [], []
    for line in lines:
        parts = _lines_of(line)
        inside.append(range(len(singles), len(singles) + len(parts)))
        singles.extend(parts)
    apart = _columns_apart(singles)

    def belong(a: int, b: int) -> bool:
        if not _should_merge(lines[a], lines[b]):
            return False
        close = [(c, d) in apart for c in inside[a] for d in inside[b] if _should_merge(singles[c], singles[d])]
        # A column found later may be a piece that is close to none of the others.
        return not all(close) if close else min(len(inside[a]), len(inside[b])) == 1

    pairs = [(a, b) for a, b in itertools.combinations(range(len(lines)), 2) if belong(a, b)]
    group_of = {index: [index] for index in range(len(lines))}
    outlines = Outlines(pixels) if pixels is not None and pairs else None

    def is_cut(a: int, b: int) -> bool:
        """Whether a border or the line of a balloon is between two of their lines."""
        # Whole balloons may overlap where their columns do not. Beside a single letter a stroke looks like a border.
        return _has_artwork_separator(lines[a], lines[b], pixels) or any(
            outlines.between(singles[c], singles[d])
            or _is_long(singles[c]) and _is_long(singles[d]) and _has_artwork_separator(singles[c], singles[d], pixels)
            for c in inside[a] for d in inside[b])

    for a, b in sorted(pairs, key=lambda pair: _distance(lines[pair[0]], lines[pair[1]])):
        one, other = group_of[a], group_of[b]
        if one is other or not _group_span_is_valid([lines[index] for index in (*one, *other)]):
            continue
        if outlines is not None and any(is_cut(c, d) for c in one for d in other):
            continue
        one.extend(other)
        for index in other:
            group_of[index] = one
    return [[lines[index] for index in sorted(group)] for index, group in group_of.items() if index == min(group)]


def merge_manga_regions(regions: list[OCRRegion], image: Image.Image | None = None) -> list[OCRRegion]:
    """Merge OCR rows/vertical columns that belong to the same compact speech area.

    Only for a whole page: a part of a Japanese one can hold nothing but Latin
    letters.
    """
    if not is_latin_page(regions):
        return _merge_lines(regions, image)
    dialogues, rest = merge_rows(regions, image)
    merged = sorted([*dialogues, *_merge_lines(rest, image)], key=lambda item: (item.box.y, item.box.x))
    return [region.model_copy(update={"id": f"{MERGED}{index}"}) for index, region in enumerate(merged, 1)]


def _merge_lines(regions: list[OCRRegion], image: Image.Image | None = None) -> list[OCRRegion]:
    """The rules for Japanese, also used for what is cut from a page to read it again."""
    filtered: list[OCRRegion] = []
    for region in regions:
        latin_text = re.sub(r"[^A-Za-z0-9]", "", region.source_text)
        if region.script_candidate == "latin" and (
            (len(latin_text) <= 3 and region.confidence < 0.8)
            or len(latin_text) <= 1
            or (region.orientation == "vertical" and len(latin_text) <= 4)
        ):
            continue
        filtered.append(region)
    regions = filtered
    regions = _remove_ruby_annotations(regions)
    pixels = None
    background_classifier = None
    if image is not None:
        import numpy as np

        pixels = np.asarray(image.convert("L"))
        background_classifier = OverlayBackgroundClassifier(image)
        regions = cut_joined_lines(regions, pixels)
    # The order in which lines were found must not decide what belongs together.
    # A short word that was read by itself is no line of the dialogue beside it.
    groups = [*_group_lines(sorted((region for region in regions if not region.stands_alone), key=_reading_place), pixels),
              *([region] for region in regions if region.stands_alone)]

    merged: list[OCRRegion] = []
    for index, group in enumerate(groups, 1):
        orientation = "vertical" if sum(item.orientation == "vertical" for item in group) > len(group) / 2 else "horizontal"
        ordered = sorted(
            group,
            key=(lambda item: (-item.box.x, item.box.y)) if orientation == "vertical" else (lambda item: (item.box.y, item.box.x)),
        )
        xs = [item.box.x for item in group]
        ys = [item.box.y for item in group]
        rights = [item.box.x + item.box.width for item in group]
        bottoms = [item.box.y + item.box.height for item in group]
        cjk = all(item.script_candidate in {"japanese", "cjk", "korean", "unknown"} for item in ordered)
        separator = "" if cjk else " "
        source_text = separator.join(item.source_text.strip() for item in ordered)
        confidence = sum(item.confidence for item in group) / len(group)
        font_sizes = sorted(
            item.source_font_size
            if item.source_font_size is not None
            else (item.box.width if item.orientation == "vertical" else item.box.height)
            for item in group
        )
        middle = len(font_sizes) // 2
        source_font_size = (
            font_sizes[middle]
            if len(font_sizes) % 2
            else (font_sizes[middle - 1] + font_sizes[middle]) / 2
        )
        meaningful_characters = re.sub(r"[^A-Za-z0-9가-힣ぁ-んァ-ン一-龯]", "", source_text)
        merged_box = Box(x=min(xs), y=min(ys), width=max(rights) - min(xs), height=max(bottoms) - min(ys))
        area_per_character = merged_box.width * merged_box.height / max(1, len(meaningful_characters))
        oversized_short_horizontal = (
            orientation == "horizontal"
            and len(meaningful_characters) <= 2
            and max(bottoms) - min(ys) > 40
            and area_per_character > 1_500
        )
        isolated_large_han = (
            orientation == "horizontal"
            and bool(re.fullmatch(r"[一-龯]", meaningful_characters))
            and area_per_character > 900
        )
        short_balloon_dialogue = (
            background_classifier is not None
            and orientation == "vertical"
            and 1 <= len(meaningful_characters) <= 2
            and confidence >= 0.45
            and bool(re.search(r"[ぁ-んァ-ン一-龯]", meaningful_characters))
            and background_classifier.classify(merged_box) == "white"
        )
        surely_read = any(item.surely_read for item in group)
        if not surely_read and (
            (len(meaningful_characters) <= 2 and confidence < 0.75 and not short_balloon_dialogue)
            or oversized_short_horizontal
            or isolated_large_han
        ):
            continue
        merged.append(
            OCRRegion(
                id=f"bubble-{index}",
                source_text=source_text,
                confidence=confidence,
                box=merged_box,
                polygon=[],
                source_polygons=[polygon for item in ordered for polygon in source_polygons(item)],
                annotation_polygons=[polygon for item in ordered for polygon in item.annotation_polygons],
                reading_hints=[hint for item in ordered for hint in item.reading_hints],
                script_candidate=ordered[0].script_candidate,
                orientation=orientation,
                source_font_size=source_font_size,
                surely_read=surely_read,
                stands_alone=any(item.stands_alone for item in group),
            )
        )
    return sorted(merged, key=lambda item: (item.box.y, -item.box.x if item.orientation == "vertical" else item.box.x))


def _crosses_columns(square: OCRRegion, region: OCRRegion) -> bool:
    """Whether a box holds a column of this balloon together with a part of the one beside it.

    Such a box is about as wide as high, so that it was taken for level writing.
    """
    if not (square.orientation == "horizontal" and region.orientation == "vertical" and len(source_polygons(square)) == 1
            and square.script_candidate in {"japanese", "cjk"} and region.script_candidate in {"japanese", "cjk"}):
        return False
    box = square.box
    letter = region.source_font_size or min(region.box.width, region.box.height)
    if not (box.width <= box.height * 1.35 and min(box.width, box.height) >= letter * 1.4):
        return False
    for polygon in source_polygons(region):
        left, top, right, bottom = _polygon_bounds(polygon) or (0, 0, 0, 0)
        if (bottom - top > (right - left) * 1.35
                and _overlap(box.x, box.width, left, right - left) >= min(box.width, right - left) * 0.25
                and _overlap(box.y, box.height, top, bottom - top) >= box.height * 0.5):
            return True
    return False


def _read_split_balloons(reading: PageReading, regions: list[OCRRegion]) -> list[OCRRegion]:
    for square in [region for region in regions if region.orientation == "horizontal"]:
        for region in regions:
            if _crosses_columns(square, region) and (whole := reading.read_whole(region, square, regions)):
                regions = [whole if other is region else other for other in regions if other is not square]
                break
    return regions


def _finish_reading(reading: PageReading, regions: list[OCRRegion], image: Image.Image) -> list[OCRRegion]:
    """Read every text once more, and the lettering no detector found."""
    import numpy as np

    from app.ocr.leftover_text import read_leftovers

    if is_latin_page(regions):
        # The reader knows Japanese only.
        return regions
    regions = _read_split_balloons(reading, reading.finish(regions))
    sized = with_letter_sizes(regions, np.asarray(image.convert("L")))
    leftovers = read_leftovers(sized, OverlayBackgroundClassifier(image), reading)
    if not leftovers:
        return regions
    # A missed column belongs to the sentence beside it, which is then read whole.
    return reading.finish(merge_manga_regions([*sized, *leftovers], image=image))


def _with_printed_readings(reading: PageReading, regions: list[OCRRegion]) -> list[OCRRegion]:
    if is_latin_page(regions):
        return regions
    try:
        return read_printed_readings(reading, regions)
    except Exception:
        # The dialogue is complete without them.
        logger.exception("Could not read the ruby of unusual words")
        return regions


class OCRDetector:
    def __init__(self, manager: OCRModelManager, cache: SQLiteCache):
        self.manager = manager
        self.cache = cache
        self.last_metrics: dict[str, float | bool | int] = {}

    async def _stored(self, key: str, latin_key: str, mixed_key: str) -> list[OCRRegion] | None:
        """Pages with English have keys of their own, so that a change of its rules leaves the others stored."""
        for wanted in (key, latin_key, mixed_key):
            cached = await self.cache.get_ocr(wanted)
            if cached:
                regions = [OCRRegion.model_validate(value) for value in json.loads(cached)]
                if wanted != key or not (is_latin_page(regions) or has_mixed_columns(regions)):
                    return regions
        return None

    async def detect(
        self,
        original_bytes: bytes,
        image: Image.Image,
        model_id: str,
        language: str,
        options: OCRPreprocessOptions,
        *,
        merge_regions: bool = True,
        fresh: bool = False,
        sounds: bool = False,
    ) -> tuple[list[OCRRegion], bool]:
        """Regions of a page and whether they were stored; ``fresh`` reads it again.

        With ``sounds`` the effects drawn on the artwork are looked for as well.
        """
        started = time.perf_counter()
        image_hash = hashlib.sha256(original_bytes).hexdigest()
        cache_options = {
            **options.model_dump(),
            "pipeline_version": OCR_PIPELINE_VERSION,
            "merge_regions": merge_regions,
            "detection_model": getattr(self.manager, "detection_model_name", None),
            "supplementary_detection_model": getattr(self.manager, "supplementary_detection_model_name", None),
            "recognition_model": (
                self.manager.recognition_model_for(model_id)
                if hasattr(self.manager, "recognition_model_for")
                else getattr(self.manager, "recognition_model_name", None)
            ),
        }
        with_onnx = getattr(self.manager, "reads_with_onnx", None)
        on_cpu = bool(with_onnx and with_onnx(model_id))
        if on_cpu:
            # Read by other means, so kept apart; the keys of the GPU stay as they were.
            cache_options["cpu_reading"] = CPU_READING_VERSION
        find_reader = getattr(self.manager, "speech_reader", None)
        reads_speech = (
            find_reader is not None and options.manga_mode and merge_regions
            and self.manager.has_speech_reader(model_id)
        )
        if reads_speech:
            cache_options["speech_reader"] = READER_VERSION
        # Pages in Latin script are not affected, so what is stored of them stays.
        latin_options, cache_options = cache_options, {**cache_options, "leftovers": LEFTOVERS_VERSION, **({"short_words": SHORT_WORDS_VERSION, "printed_readings": PRINTED_READINGS_VERSION, "sounds": sounds} if reads_speech else {})}
        key = self.cache.ocr_key(image_hash, model_id, language, cache_options)
        latin_key = self.cache.ocr_key(image_hash, model_id, language, {**latin_options, "latin_rows": LATIN_ROWS_VERSION})
        mixed_key = self.cache.ocr_key(image_hash, model_id, language, {**cache_options, "mixed_columns": MIXED_COLUMNS_VERSION})
        regions = None if fresh else await self._stored(key, latin_key, mixed_key)
        if regions is not None:
            self.last_metrics = {
                "cache_hit": True,
                "regions": len(regions),
                "total_ms": round((time.perf_counter() - started) * 1000, 1),
            }
            logger.info("OCR pipeline metrics: %s", self.last_metrics)
            return regions, True
        metrics: dict[str, float | bool | int] = {"cache_hit": False}
        page_reading: asyncio.Task[PageReading] | None = None
        reading_ahead: asyncio.Task[None] | None = None
        if reads_speech:
            async def open_reading() -> PageReading:
                return PageReading(await find_reader(model_id), image)

            async def read_again(bounds: tuple[int, int, int, int]) -> tuple[str, float]:
                try:
                    reading = await page_reading
                    return await asyncio.to_thread(reading.read_crop, bounds)
                except Exception:
                    # Then the page keeps what the first reader is sure of.
                    logger.exception("Could not read a doubtful text again")
                    metrics["speech_failed"] = True
                    return "", 0.0

            async def read_words(places: list[tuple[int, int, int, int]]) -> list[tuple[str, float]]:
                try:
                    reading = await page_reading
                    return await asyncio.to_thread(reading.read_crops, places)
                except Exception:
                    logger.exception("Could not read the short words")
                    metrics["speech_failed"] = True
                    return [("", 0.0)] * len(places)

            async def read_ahead(known: list[OCRRegion]) -> None:
                if is_latin_page(known):
                    return
                reading = await page_reading
                await asyncio.to_thread(lambda: reading.read_ahead(merge_manga_regions(known, image=image)))

            # The first page opens the reader while the GPU finds the text.
            page_reading = asyncio.create_task(open_reading())
        stage_started = time.perf_counter()
        scaled, actual_scale = await asyncio.to_thread(scaled_image, image, options)
        processed = await asyncio.to_thread(enhanced_image, scaled, options)
        metrics["preprocess_ms"] = round((time.perf_counter() - stage_started) * 1000, 1)
        second_look: asyncio.Task[Image.Image] | None = None
        if options.manga_mode and options.contrast > 1 and not on_cpu:
            # Ready by the time the GPU has found most of the text. Latin pages do not need it.
            second_look = asyncio.create_task(asyncio.to_thread(
                enhanced_image, scaled, options.model_copy(update={"contrast": 1.0})))
        stage_started = time.perf_counter()
        async with self.manager.acquire(model_id) as engine:
            metrics["model_load_ms"] = round((time.perf_counter() - stage_started) * 1000, 1)
            try:
                import numpy as np
                engine_input = np.asarray(processed)
            except ImportError:
                engine_input = processed
            stage_started = time.perf_counter()
            if hasattr(engine, "predict"):
                raw = await asyncio.to_thread(lambda: list(engine.predict(engine_input)))
            else:
                raw = await asyncio.to_thread(engine.ocr, engine_input, cls=options.orientation)
            regions = _parse_paddle_result(raw, actual_scale, options.min_confidence, whole_page=True)
            metrics["primary_ocr_ms"] = round((time.perf_counter() - stage_started) * 1000, 1)
            if page_reading is not None:
                reading_ahead = asyncio.create_task(read_ahead(regions))
            if options.manga_mode:
                find_detector = getattr(self.manager, "supplementary_detector", None)
                supplementary = await find_detector(model_id) if find_detector else None
                if supplementary is not None:
                    from app.ocr.missing_text import (
                        DETECTOR_MIB, DETECTOR_PIXELS, SMALL_DETECTOR_PIXELS,
                        MissingTextError, keep_short_balloon_words, recover_missing_text,
                    )

                    stage_started = time.perf_counter()
                    available = await self.manager.available_gpu_mib() if hasattr(self.manager, "available_gpu_mib") else None
                    pixels = SMALL_DETECTOR_PIXELS if available is not None and available < DETECTOR_MIB else DETECTOR_PIXELS
                    if on_cpu:
                        pixels = CPU_DETECTOR_PIXELS
                    metrics["detector_pixels"] = pixels
                    plain = None
                    # A second look takes a tenth of a second on a GPU, but far longer on a CPU.
                    if second_look is not None and not is_latin_page(regions):
                        plain = await second_look
                    try:
                        regions = await recover_missing_text(
                            engine, supplementary, image, processed, actual_scale, regions, pixels,
                            read_again if reads_speech else None, plain,
                            read_words if reads_speech and not is_latin_page(regions) else None, sounds)
                    except MissingTextError:
                        # Never fail an otherwise valid page, but do not cache
                        # the incomplete result either.
                        logger.exception("Could not recover missing text")
                        metrics["missing_text_failed"] = True
                    regions = keep_short_balloon_words(regions, OverlayBackgroundClassifier(image), np.asarray(image.convert("L")))
                    metrics["missing_text_ms"] = round((time.perf_counter() - stage_started) * 1000, 1)
                stage_started = time.perf_counter()
                regions = await _refine_vertical_furigana_regions(engine, image, regions)
                metrics["furigana_refine_ms"] = round((time.perf_counter() - stage_started) * 1000, 1)
                stage_started = time.perf_counter()
                regions = await _refine_multiline_horizontal_regions(
                    engine,
                    processed,
                    regions,
                    actual_scale,
                    options.min_confidence,
                )
                metrics["multiline_refine_ms"] = round((time.perf_counter() - stage_started) * 1000, 1)
                stage_started = time.perf_counter()
                if actual_scale <= 1.5:
                    regions = await _recover_horizontal_cluster_gaps(
                        engine,
                        image,
                        regions,
                        options,
                    )
                metrics["horizontal_gap_ms"] = round((time.perf_counter() - stage_started) * 1000, 1)
                stage_started = time.perf_counter()
                regions = await _recover_vertical_text_near_large_effect_fragments(
                    engine,
                    image,
                    regions,
                    options,
                )
                metrics["vertical_recovery_ms"] = round((time.perf_counter() - stage_started) * 1000, 1)
                if merge_regions:
                    stage_started = time.perf_counter()
                    # Before merging, while every region is a single line.
                    regions = [region.model_copy(update={"source_text": normalize(region.source_text)})
                               if language == "ja" or region.script_candidate == "japanese" else region
                               for region in regions]
                    regions = await recover_name_readings(engine, image, regions)
                    metrics["name_readings_ms"] = round((time.perf_counter() - stage_started) * 1000, 1)
                    stage_started = time.perf_counter()
                    regions = await _recover_missing_balloon_columns(
                        engine,
                        image,
                        merge_manga_regions(regions, image=image),
                    )
                    metrics["balloon_column_recovery_ms"] = round(
                        (time.perf_counter() - stage_started) * 1000,
                        1,
                    )
        if options.manga_mode and merge_regions:
            regions = merge_manga_regions(regions, image=image)
        if page_reading is not None:
            stage_started = time.perf_counter()
            try:
                reading = await page_reading
                reading.stop_reading_ahead()
                await reading_ahead
                regions = await asyncio.to_thread(_finish_reading, reading, regions, image)
                ruby_started = time.perf_counter()
                regions = await asyncio.to_thread(_with_printed_readings, reading, regions)
                metrics["printed_readings_ms"] = round((time.perf_counter() - ruby_started) * 1000, 1)
            except Exception:
                # PaddleOCR's reading is still usable, but is not kept.
                logger.exception("Could not read the dialogue again")
                metrics["speech_failed"] = True
            metrics["speech_ms"] = round((time.perf_counter() - stage_started) * 1000, 1)
        if options.manga_mode and merge_regions:
            regions = absorb_ruby_pieces(with_letter_sizes(regions, np.asarray(image.convert("L"))))
        if not metrics.get("missing_text_failed") and not metrics.get("speech_failed"):
            wanted = latin_key if is_latin_page(regions) else mixed_key if has_mixed_columns(regions) else key
            await self.cache.put_ocr(wanted, json.dumps([r.model_dump() for r in regions], ensure_ascii=False))
        metrics["regions"] = len(regions)
        metrics["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
        self.last_metrics = metrics
        logger.info("OCR pipeline metrics: %s", self.last_metrics)
        return regions, False
