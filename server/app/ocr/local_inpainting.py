from __future__ import annotations

import gc
import hashlib
import importlib.util
import math
import logging
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import psutil

from app.models.schemas import OCRRegion
from app.ocr.detector import source_polygons
from app.ocr.dilation import dilated
from app.ocr.restoration_model import TILE_SIZE, GraphicsCardSession, RestorationModel, return_graphics_memory


logger = logging.getLogger(__name__)
MODEL_FILENAME = "lama_fp32.onnx"
MODEL_SHA256 = "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"
MODEL_URL = "https://huggingface.co/Carve/LaMa-ONNX/resolve/c3c0c9e468934d62e79c329e35d82dd09ff8c444/lama_fp32.onnx"
# Pixels from the middle of a hole to its edge up to which the model can still
# tell what belongs there. A larger hole, such as a title, is filled in a
# smaller picture, which then also needs one prediction instead of many.
DEEPEST_HOLE = 48
SMALLEST_SCALE = 0.2
# Deep inside such a hole the model draws a grid of its own; this blur leaves
# the colours around the title as a soft ground for its translation.
SOFT = 16
# Texts far apart on a page share a prediction as well: up to four are put side
# by side, each with the artwork around it. On 12 known pictures this was hardly
# further from the original (34 instead of 32 of 255), in a quarter of the time.
CELL_SIZE = TILE_SIZE // 2
CELL_CONTEXT = 24
# How much smaller than in a prediction of its own a text may become for that.
LEAST_SHARED_SCALE = 0.55


def _depth(mask: np.ndarray) -> float:
    """Pixels from the middle of the hole to its edge."""
    return float(cv2.distanceTransform(np.pad(np.uint8(mask > 0), 1), cv2.DIST_L2, 5).max())


def _smaller_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """A pixel that holds any part of a letter must not serve as a sample."""
    return np.uint8(cv2.resize(np.float32(mask > 0), size, interpolation=cv2.INTER_AREA) > 0) * 255


def _softened(result: np.ndarray, mask: np.ndarray) -> np.ndarray:
    inwards = cv2.distanceTransform(np.uint8(mask > 0), cv2.DIST_L2, 5)
    weight = np.clip(inwards / (2 * SOFT), 0, 1)[:, :, None]
    return np.uint8(np.rint(result * (1 - weight) + cv2.GaussianBlur(result, (0, 0), SOFT) * weight))


@dataclass
class _Cell:
    """A part of the page that shares a prediction with others."""

    group: tuple[int, int, int, int]
    left: int
    top: int
    size: int
    filled: np.ndarray | None = None


def default_model_path() -> Path:
    configured = os.environ.get("WIT_INPAINT_MODEL_PATH")
    if configured:
        return Path(configured)
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "inpainting-models" / MODEL_FILENAME
    return Path(__file__).resolve().parents[3] / "models" / "inpainting" / MODEL_FILENAME


def _tile_starts(start: int, end: int, extent: int) -> list[int]:
    if extent <= TILE_SIZE:
        return [0]
    if end - start <= TILE_SIZE - 48:
        centered = max(0, min(extent - TILE_SIZE, (start + end - TILE_SIZE) // 2))
        # Nearby text usually shares a tile, so one prediction can clean
        # several captions. Keep at least 24 pixels of surrounding context.
        snapped = max(0, min(extent - TILE_SIZE, round(centered / 64) * 64))
        return [snapped if snapped <= start - 24 and snapped + TILE_SIZE >= end + 24 else centered]
    first = max(0, min(extent - TILE_SIZE, start - 48))
    positions = [first]
    while positions[-1] + TILE_SIZE < end:
        following = min(extent - TILE_SIZE, positions[-1] + TILE_SIZE - 96)
        if following == positions[-1]:
            break
        positions.append(following)
    return positions


# Opening and verifying the model takes several times longer than using it, so
# consecutive pages share one session until the idle release drops it.
_shared_sessions: dict[tuple[Path, bool], object] = {}
_shared_lock = threading.Lock()
# Set for each page: the graphics card is 40 times as fast, but only when the
# other models leave it enough memory.
_on_graphics_card = False


def use_graphics_card(allowed: bool) -> None:
    global _on_graphics_card
    _on_graphics_card = allowed


def on_graphics_card() -> bool:
    return _on_graphics_card


def release_shared_session() -> None:
    with _shared_lock:
        loaded = list(_shared_sessions.values())
        _shared_sessions.clear()
    if loaded:
        on_card = any(isinstance(session, GraphicsCardSession) for session in loaded)
        loaded.clear()
        gc.collect()
        if on_card:
            return_graphics_memory()


def release_graphics_session() -> None:
    """Free only what lies on the graphics card."""
    with _shared_lock:
        on_card = [key for key, session in _shared_sessions.items() if isinstance(session, GraphicsCardSession)]
        for key in on_card:
            del _shared_sessions[key]
    if on_card:
        gc.collect()
        return_graphics_memory()


def preload_shared_session() -> None:
    """Open the model early so the first page with artwork does not wait."""
    try:
        engine = LocalBackgroundInpainter(np.zeros((1, 1, 3), dtype=np.uint8), [])
        if engine.available:
            engine._get_session()
    except Exception:
        # The page itself reports the problem if it really needs the model.
        logger.warning("Could not preload the background restoration model")


class LocalBackgroundInpainter:
    """Request-scoped offline LaMa restoration. No runtime downloads or uploads."""

    def __init__(self, pixels: np.ndarray, regions: list[OCRRegion], model_path: Path | None = None, allowed: bool = True) -> None:
        self.pixels = pixels
        self.model_path = model_path if model_path is not None else default_model_path()
        self.available = allowed and self.model_path.is_file() and importlib.util.find_spec("onnxruntime") is not None
        self._session = None
        self._cache: dict[tuple[int, int, bytes], np.ndarray] = {}
        self._groups: list[tuple[int, int, int, int]] = []
        self._shared: list[list[_Cell]] = []
        self.context_mask = np.zeros(pixels.shape[:2], dtype=np.uint8)
        self.cover(regions)

    def cover(self, regions: list[OCRRegion]) -> None:
        """Hide the whole lines of these texts from the model; of others only what it draws anew."""
        self.context_mask = np.zeros(self.pixels.shape[:2], dtype=np.uint8)
        for region in regions:
            owned = np.zeros_like(self.context_mask)
            for polygon in [*source_polygons(region), *region.annotation_polygons]:
                points = np.asarray(polygon, dtype=np.float64)
                if points.ndim == 2 and points.shape[1] == 2 and len(points) >= 3 and np.isfinite(points).all():
                    cv2.fillPoly(owned, [np.rint(points).astype(np.int32)], 255)
            font = region.source_font_size or min(region.box.width, region.box.height)
            if not math.isfinite(font) or font <= 0:
                continue
            radius = max(3, min(8, math.ceil(font * 0.14)))
            self.context_mask |= dilated(owned, radius)

    def share_tiles(self, masks: list[tuple[np.ndarray, int, int]]) -> None:
        """Announce every mask to restore, so that near ones share a prediction.

        Each prediction takes seconds. It covers 512 pixels, and depends on the
        masked pixels, so all masks must be known before the first one runs.
        """
        self._groups, depths = [], []
        for mask, left, top in masks:
            if not np.any(mask):
                continue
            height, width = mask.shape
            self.context_mask[top:top + height, left:left + width] |= mask
            ys, xs = np.nonzero(mask)
            group = (left + int(xs.min()), top + int(ys.min()), left + int(xs.max()) + 1, top + int(ys.max()) + 1)
            depths.append((group, _depth(mask)))
            merged = True
            while merged:
                merged = False
                for other in self._groups:
                    union = (min(group[0], other[0]), min(group[1], other[1]), max(group[2], other[2]), max(group[3], other[3]))
                    # Leave 24 pixels of context on every side of the text.
                    if union[2] - union[0] <= TILE_SIZE - 48 and union[3] - union[1] <= TILE_SIZE - 48:
                        self._groups.remove(other)
                        group, merged = union, True
                        break
            self._groups.append(group)
        cells = [cell for group in self._groups if (cell := self._cell(group, max(
            depth for (x0, y0, x1, y1), depth in depths
            if group[0] <= x0 and group[1] <= y0 and x1 <= group[2] and y1 <= group[3])))]
        self._shared = [cells[start:start + 4] for start in range(0, len(cells), 4) if len(cells) - start > 1]

    def _cell(self, group: tuple[int, int, int, int], depth: float) -> _Cell | None:
        """The surroundings of a group for a shared prediction, unless it would lose too much there."""
        alone = max(SMALLEST_SCALE, min(1, DEEPEST_HOLE / depth))
        scale = min(alone, (CELL_SIZE - 2 * CELL_CONTEXT) / max(group[2] - group[0], group[3] - group[1]))
        size = math.ceil(CELL_SIZE / scale)
        height, width = self.pixels.shape[:2]
        if scale < LEAST_SHARED_SCALE * alone or size > min(height, width):
            return None
        return _Cell(group, max(0, min(width - size, (group[0] + group[2] - size) // 2)),
                     max(0, min(height - size, (group[1] + group[3] - size) // 2)), size)

    def _fill_shared(self, cells: list[_Cell]) -> None:
        image, mask = np.zeros((TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8), np.zeros((TILE_SIZE, TILE_SIZE), dtype=np.uint8)
        places = [(slice(row, row + CELL_SIZE), slice(column, column + CELL_SIZE)) for row in (0, CELL_SIZE) for column in (0, CELL_SIZE)]
        for cell, place in zip(cells, places):
            window = slice(cell.top, cell.top + cell.size), slice(cell.left, cell.left + cell.size)
            image[place] = cv2.resize(self.pixels[window], (CELL_SIZE, CELL_SIZE), interpolation=cv2.INTER_AREA)
            mask[place] = _smaller_mask(self.context_mask[window], (CELL_SIZE, CELL_SIZE))
        prediction = self._predict(image, mask)
        for cell, place in zip(cells, places):
            cell.filled = cv2.resize(prediction[place], (cell.size, cell.size), interpolation=cv2.INTER_CUBIC)

    def _predict(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        inputs = {
            "image": np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32) / 255,
            "mask": np.ascontiguousarray(mask[None, None] > 0, dtype=np.float32),
        }
        session = self._get_session()
        output = self._from_graphics_card(session, inputs) if isinstance(session, GraphicsCardSession) else None
        if output is None:
            session = self._get_session()
            try:
                output = session.run(["output"], inputs)[0]
            except Exception as error:
                raise RuntimeError("The background could not be redrawn") from error
        if output.shape != (1, 3, TILE_SIZE, TILE_SIZE) or not np.isfinite(output).all():
            raise RuntimeError("The redrawn background is not usable")
        return np.clip(np.rint(output[0].transpose(1, 2, 0)), 0, 255).astype(np.uint8)

    def _from_graphics_card(self, session: GraphicsCardSession, inputs: dict[str, np.ndarray]) -> np.ndarray | None:
        """None when the card has failed, so that the CPU takes over for this page."""
        try:
            output = session.run(["output"], inputs)[0]
            if np.isfinite(output).all():
                return output
            logger.warning("The graphics card returned an unusable restoration")
        except Exception:
            logger.warning("Could not restore on the graphics card", exc_info=True)
        use_graphics_card(False)
        self._session = None
        return None

    def _get_session(self):
        if self._session is None:
            with _shared_lock:
                key = self.model_path, _on_graphics_card
                self._session = _shared_sessions.get(key)
                if self._session is None:
                    self._session = _shared_sessions[key] = self._open_session()
        return self._session

    def _open_session(self):
        data = self.model_path.read_bytes()
        if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
            raise RuntimeError("The model for backgrounds is damaged")
        try:
            model = RestorationModel(data)
            if _on_graphics_card:
                try:
                    return GraphicsCardSession(model)
                except Exception:
                    logger.warning("Could not open the restoration model on the graphics card", exc_info=True)
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = min(8, max(1, psutil.cpu_count(logical=False) or 1))
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            return ort.InferenceSession(model.for_onnx_runtime(), sess_options=options, providers=["CPUExecutionProvider"])
        except Exception as error:
            raise RuntimeError("The model for backgrounds could not be opened") from error

    def restore(self, pixels: np.ndarray, mask: np.ndarray, left: int, top: int) -> np.ndarray:
        if not np.any(mask):
            return pixels.copy()
        if not self.available:
            return cv2.inpaint(pixels, mask, 3, cv2.INPAINT_TELEA)
        depth = _depth(mask)
        ys, xs = np.nonzero(mask)
        x0, y0, x1, y1 = left + int(xs.min()), top + int(ys.min()), left + int(xs.max()) + 1, top + int(ys.max()) + 1
        for cells in self._shared:
            for cell in cells:
                if cell.group[0] <= x0 and cell.group[1] <= y0 and x1 <= cell.group[2] and y1 <= cell.group[3]:
                    if cell.filled is None:
                        self._fill_shared(cells)
                    result = pixels.copy()
                    result[ys, xs] = cell.filled[ys + top - cell.top, xs + left - cell.left]
                    return _softened(result, mask) if depth > DEEPEST_HOLE else result
        if depth > DEEPEST_HOLE:
            return self._restore_smaller(pixels, mask, left, top, max(SMALLEST_SCALE, DEEPEST_HOLE / depth))
        return self._restore_tiles(pixels, mask, left, top)

    def _restore_tiles(self, pixels: np.ndarray, mask: np.ndarray, left: int, top: int) -> np.ndarray:
        height, width = self.pixels.shape[:2]
        region_height, region_width = mask.shape
        ys, xs = np.nonzero(mask)
        x0, y0, x1, y1 = left + int(xs.min()), top + int(ys.min()), left + int(xs.max()) + 1, top + int(ys.max()) + 1
        x0, y0, x1, y1 = next((group for group in self._groups if group[0] <= x0 and group[1] <= y0
                               and group[2] >= x1 and group[3] >= y1), (x0, y0, x1, y1))
        xs, ys = _tile_starts(x0, x1, width), _tile_starts(y0, y1, height)
        context = self.context_mask.copy()
        context[top:top + region_height, left:left + region_width] |= mask
        total = np.zeros((*mask.shape, 3), dtype=np.float32)
        weights = np.zeros(mask.shape, dtype=np.float32)
        for tile_y in ys:
            for tile_x in xs:
                image = self.pixels[tile_y:tile_y + TILE_SIZE, tile_x:tile_x + TILE_SIZE]
                tile_mask = context[tile_y:tile_y + TILE_SIZE, tile_x:tile_x + TILE_SIZE]
                key = (tile_x, tile_y, hashlib.sha256(tile_mask.tobytes()).digest())
                prediction = self._cache.get(key)
                tile_h, tile_w = image.shape[:2]
                if prediction is None:
                    border = cv2.BORDER_REFLECT_101 if min(tile_h, tile_w) > 1 else cv2.BORDER_REPLICATE
                    padded = cv2.copyMakeBorder(image, 0, TILE_SIZE - tile_h, 0, TILE_SIZE - tile_w, border)
                    padded_mask = cv2.copyMakeBorder(tile_mask, 0, TILE_SIZE - tile_h, 0, TILE_SIZE - tile_w, border)
                    prediction = self._predict(padded, padded_mask)[:tile_h, :tile_w]
                    if len(self._cache) >= 8:
                        self._cache.pop(next(iter(self._cache)))
                    self._cache[key] = prediction
                x0, y0 = max(left, tile_x), max(top, tile_y)
                x1, y1 = min(left + region_width, tile_x + tile_w), min(top + region_height, tile_y + tile_h)
                if x1 <= x0 or y1 <= y0:
                    continue
                px = np.arange(x0 - tile_x, x1 - tile_x)
                py = np.arange(y0 - tile_y, y1 - tile_y)
                confidence = np.minimum(np.minimum(px + 1, tile_w - px)[None, :], np.minimum(py + 1, tile_h - py)[:, None]).astype(np.float32)
                confidence = np.minimum(confidence, 48)
                target = (slice(y0 - top, y1 - top), slice(x0 - left, x1 - left))
                source = prediction[y0 - tile_y:y1 - tile_y, x0 - tile_x:x1 - tile_x]
                total[target] += source * confidence[:, :, None]
                weights[target] += confidence
        owned = mask > 0
        if np.any(weights[owned] == 0):
            raise RuntimeError("A part of the background was not redrawn")
        result = pixels.copy()
        result[owned] = np.clip(np.rint(total[owned] / weights[owned, None]), 0, 255).astype(np.uint8)
        return result

    def _restore_smaller(self, pixels: np.ndarray, mask: np.ndarray, left: int, top: int, scale: float) -> np.ndarray:
        height, width = self.pixels.shape[:2]
        size = max(1, round(width * scale)), max(1, round(height * scale))
        context, hole = self.context_mask.copy(), np.zeros((height, width), dtype=np.uint8)
        hole[top:top + mask.shape[0], left:left + mask.shape[1]] = np.uint8(mask > 0) * 255
        smaller = LocalBackgroundInpainter(cv2.resize(self.pixels, size, interpolation=cv2.INTER_AREA), [], self.model_path)
        smaller.context_mask = _smaller_mask(context | hole, size)
        small_hole = _smaller_mask(hole, size)
        smaller._session = self._get_session()
        filled = smaller._restore_tiles(smaller.pixels, small_hole, 0, 0)
        filled = cv2.resize(filled, (width, height), interpolation=cv2.INTER_CUBIC)[top:top + mask.shape[0], left:left + mask.shape[1]]
        result = pixels.copy()
        result[mask > 0] = filled[mask > 0]
        return _softened(result, mask)

    def close(self) -> None:
        self._session = None
        self._cache.clear()
        self._shared.clear()
