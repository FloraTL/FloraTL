"""Read the Japanese text of each balloon again with CharSpot.

PaddleOCR finds the text and reads the ruby, but mixes ruby into the dialogue
and misreads small print. CharSpot detects every character of a crop by itself
and leaves ruby out. It runs on the CPU, so the translation model keeps the GPU.

``_prepare`` and ``_characters`` are adapted from manga-ocr-charspot
(Apache License 2.0, see models/reading/NOTICE.md).
"""
from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from app.core.names import find_names, normalize
from app.models.schemas import Box, OCRRegion, ReadingHint
from app.ocr.name_readings import plausible

logger = logging.getLogger(__name__)
MODEL_FILENAME = "charspot_v2_base.onnx"
MODEL_SHA256 = "c61c913a4ee3161552feb298c9ffa59b713de17c12c481d6fc9b01ca95240107"
MODEL_URL = "https://huggingface.co/muscgab/manga-ocr-charspot-v2-base/resolve/3f3bbaed5d98be333f4b61d39cc83edde42ad571/model_fast.onnx"
VOCABULARY_FILENAME = "charspot_vocab.json"
READER_VERSION = "charspot-v2-base-1"
# Raise it when the reading of English on its side changes: only stored pages that have it are then read again.
MIXED_COLUMNS_VERSION = 1
# On 40 manga pages dialogue scored 0.80 or more on average, and artwork that
# had been taken for text mostly 0.73 or less.
MINIMUM_CONFIDENCE = 0.75
_CLASSES = 6818
_REJECTED = 6830
_CELL = 16
_CELLS = 256
# A letter that is read alone needs fewer cells than a balloon gives it.
_CELLS_A_LETTER, _FEWEST_CELLS = 2.5, 32
# As PaddleOCR prints them, so that stored translations and names still match.
_MARKS = str.maketrans("!?", "！？")
_JAPANESE = re.compile(r"[ぁ-んァ-ヶ一-龯々]")
# English inside a vertical line lies on its side, and is read upright as a row
# of doubtful characters. Characters below this may be a part of such words.
DOUBTFUL = 0.85
# A Japanese character read with this is one, even if a lone letter fits as well.
SURE = 0.9
# Shorter words are printed upright, and a few strokes on their side can look like one.
FEWEST_LETTERS = 3
# Two words are at least this far apart in heights of the line, and further than
# the usual two letters.
WORD_GAP, WIDER = 0.2, 1.8
# The Japanese before and after them is at least this far away.
APART = 0.1
# Lettering differs from the paper around it by more than this.
INK = 60
_LETTER = re.compile(r"[A-Za-z]")
_ENGLISH = re.compile(r"[A-Za-z0-9 .,:;&'!?/+-]+")

# A character, its confidence, and its left, top, right and bottom in the crop.
Glyph = tuple[str, float, tuple[float, float, float, float]]


def default_model_dir() -> Path:
    configured = os.environ.get("WIT_READING_MODEL_DIR")
    if configured:
        return Path(configured)
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "reading-models"
    return Path(__file__).resolve().parents[3] / "models" / "reading"


def _characters(path: Path) -> list[str]:
    known = json.loads(path.read_text(encoding="utf-8"))["characters"]
    if len(known) > _CLASSES:
        raise ValueError("Unexpected CharSpot character list")
    marks = [a + b for a in "!?" for b in "!?"] + [a + b + c for a in "!?" for b in "!?" for c in "!?"]
    return [*known, *[""] * (_CLASSES - len(known)), *marks]


def _fit(crop: Image.Image, cells: int = _CELLS) -> tuple[int, int, float]:
    """The rows and columns of cells for a crop, at most ``cells``, and its scale."""
    low, high = 1e-4, 1000.0
    for _ in range(60):
        middle = (low + high) / 2
        if math.ceil(crop.height * middle / 14) * math.ceil(crop.width * middle / 14) <= cells:
            low = middle
        else:
            high = middle
    return math.ceil(crop.height * low / 14), math.ceil(crop.width * low / 14), low * _CELL / 14


def _prepare(crop: Image.Image, cells: int = _CELLS) -> np.ndarray:
    """Scale the crop to its cells and pad it with its border colour."""
    rows, columns, scale = _fit(crop, cells)
    width = max(1, min(columns * _CELL, round(crop.width * scale)))
    height = max(1, min(rows * _CELL, round(crop.height * scale)))
    small = np.asarray(crop.resize((width, height), Image.Resampling.BICUBIC), np.uint8)
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    padded = np.empty((rows * _CELL, columns * _CELL, 3), np.uint8)
    padded[:] = np.median(border, axis=0).astype(np.uint8)
    padded[:height, :width] = small
    return np.ascontiguousarray(padded.transpose(2, 0, 1)[None], np.float32)


def _middle(glyph: Glyph) -> float:
    return (glyph[2][1] + glyph[2][3]) / 2


def _columns(glyphs: list[Glyph]) -> list[list[Glyph]]:
    """The columns of a vertical text from the right, each from the top; none for rows."""
    middles = [((box[0] + box[2]) / 2, (box[1] + box[3]) / 2) for _, _, box in glyphs]
    down = sum(abs(b[1] - a[1]) > abs(b[0] - a[0]) for a, b in zip(middles, middles[1:]))
    if 2 * down <= len(glyphs) - 1:
        return []
    width = float(np.median([box[2] - box[0] for _, _, box in glyphs]))
    columns: list[list[Glyph]] = []
    before = math.inf
    for (x, _), glyph in sorted(zip(middles, glyphs), key=lambda found: -found[0][0]):
        if before - x > width / 2:
            columns.append([])
        columns[-1].append(glyph)
        before = x
    return [sorted(column, key=lambda glyph: glyph[2][1] + glyph[2][3]) for column in columns]


def _doubtful_runs(column: list[Glyph], letter: float) -> list[tuple[int, int]]:
    """Parts of a column that may be words on their side, with a character around them."""
    doubtful = {place for place, (character, score, _) in enumerate(column) if score < DOUBTFUL or _LETTER.search(character)}
    # Letters on their side can also be left out, which leaves a hole.
    holes = {place for place, (above, below) in enumerate(zip(column, column[1:])) if below[2][1] - above[2][3] > letter}
    runs: list[list[int]] = []
    for place in sorted(doubtful | holes | {place + 1 for place in holes}):
        if runs and place - runs[-1][-1] <= 3:
            runs[-1].append(place)
        else:
            runs.append([place])
    return [(max(0, run[0] - 1), min(len(column), run[-1] + 2)) for run in runs if len(run) > 1]


def _english(glyphs: list[Glyph]) -> list[Glyph]:
    """The longest English part of a row, without marks at its start."""
    parts: list[list[Glyph]] = [[]]
    for glyph in glyphs:
        if _ENGLISH.fullmatch(glyph[0]) and (parts[-1] or _LETTER.search(glyph[0])):
            parts[-1].append(glyph)
        elif parts[-1]:
            parts.append([])
    return max(parts, key=len)


def _letters(glyphs: list[Glyph]) -> int:
    return sum(len(_LETTER.findall(character)) for character, _, _ in glyphs)


def _gaps(glyphs: list[Glyph], line: Image.Image) -> list[int]:
    """How much paper shows between each character of a row and the next."""
    pixels = np.asarray(line.convert("L"), np.int16)
    blank = ~(np.abs(pixels - int(np.median(pixels))) > INK).any(axis=0)
    gaps = []
    for (_, _, before), (_, _, after) in zip(glyphs, glyphs[1:]):
        between = blank[round((before[0] + before[2]) / 2):round((after[0] + after[2]) / 2)]
        edges = np.flatnonzero(np.diff(np.pad(between.astype(np.int8), 1)))
        gaps.append(int(max(edges[1::2] - edges[::2], default=0)))
    return gaps


def _spaced(glyphs: list[Glyph], line: Image.Image) -> str:
    """The text of a row, with a space between two words."""
    gaps = _gaps(glyphs, line)
    wide = max(WORD_GAP * line.height, WIDER * float(np.median(gaps))) if gaps else 0
    return glyphs[0][0] + "".join((" " if gap > wide else "") + glyph[0] for gap, glyph in zip(gaps, glyphs[1:]))


def _told(glyphs: list[Glyph]) -> tuple[str, float]:
    if not glyphs:
        return "", 0.0
    return "".join(character for character, _, _ in glyphs), float(np.mean([score for _, score, _ in glyphs]))


class SpeechReader:
    def __init__(self, directory: Path) -> None:
        import onnxruntime as ort

        path = directory / MODEL_FILENAME
        with path.open("rb") as model:
            if hashlib.file_digest(model, "sha256").hexdigest() != MODEL_SHA256:
                raise RuntimeError("Damaged CharSpot model")
        self.characters = _characters(directory / VOCABULARY_FILENAME)
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(6, max(1, (os.cpu_count() or 2) // 2))
        options.inter_op_num_threads = 1
        # Idle threads must not keep the CPU busy between pages.
        options.add_session_config_entry("session.force_spinning_stop", "1")
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])

    def _glyphs(self, crop: Image.Image, cells: int = _CELLS) -> list[Glyph]:
        """The characters of a crop in reading order."""
        boxes, scores, ids, order = self.session.run(None, {"img": _prepare(crop, cells)})
        scale = _fit(crop, cells)[2]
        return [(self.characters[int(ids[place])], float(scores[place]), tuple(float(side) / scale for side in boxes[place]))
                for place in order if int(ids[place]) != _REJECTED]

    def _with_sideways_english(self, crop: Image.Image, glyphs: list[Glyph]) -> list[Glyph]:
        """Replace what was read upright where English lies on its side in a column."""
        columns, found = _columns(glyphs), False
        letter = float(np.median([box[3] - box[1] for _, _, box in glyphs])) if glyphs else 0
        for column in columns:
            for start, end in reversed(_doubtful_runs(column, letter)):
                words = self._sideways(crop, column[start:end])
                if words is None:
                    continue
                inside = [place for place in range(start, end) if words[2][1] <= _middle(column[place]) <= words[2][3]]
                first = inside[0] if inside else next((place for place in range(start, end) if _middle(column[place]) > words[2][1]), end)
                column[first:first + len(inside)] = [words]
                found = True
        # The order of the reader may be wrong as well where it could not read.
        return [glyph for column in columns for glyph in column] if found else glyphs

    def _sideways(self, crop: Image.Image, upright: list[Glyph]) -> Glyph | None:
        """English on its side in this part of a column, if it reads better than upright."""
        boxes = [box for _, _, box in upright]
        bounds = (max(0, math.floor(min(box[0] for box in boxes))), max(0, math.floor(boxes[0][1])),
                  min(crop.width, math.ceil(max(box[2] for box in boxes))), min(crop.height, math.ceil(boxes[-1][3])))
        if bounds[2] - bounds[0] < 2 or bounds[3] - bounds[1] < 2:
            return None
        line = crop.crop(bounds).transpose(Image.Transpose.ROTATE_90)
        words = _english(self._glyphs(line))

        def japanese(place: int) -> float:
            """How surely the upright character there is Japanese, which looks like a letter on its side."""
            middle = bounds[1] + (words[place][2][0] + words[place][2][2]) / 2
            return max((score for character, score, box in upright
                        if box[1] <= middle <= box[3] and not _ENGLISH.fullmatch(character)), default=0)

        for end, pair in ((0, slice(2)), (-1, slice(-2, None))):
            while words and (japanese(end) >= words[end][1] or (
                    _letters(words) > FEWEST_LETTERS and japanese(end) >= SURE and max(_gaps(words[pair], line), default=0) > APART * line.height)):
                words.pop(end)
        if _letters(words) < FEWEST_LETTERS:
            return None
        top, bottom = bounds[1] + words[0][2][0], bounds[1] + words[-1][2][2]
        sure = float(np.mean([score for _, score, _ in words]))
        replaced = [glyph[1] for glyph in upright if top <= _middle(glyph) <= bottom]
        if sure < DOUBTFUL or (replaced and sure <= np.mean(replaced)):
            return None
        return _spaced(words, line), sure, (bounds[0], top, bounds[2], bottom)

    def letters(self, crop: Image.Image) -> list[Glyph]:
        """The characters in reading order, English on its side as words."""
        crop = crop.convert("RGB")
        return self._with_sideways_english(crop, self._glyphs(crop))

    def few_letters(self, crop: Image.Image, letter: float) -> list[Glyph]:
        """A few small characters, ``letter`` high in the crop. Takes the time such a small picture needs."""
        return self._glyphs(crop.convert("RGB"), min(_CELLS, max(_FEWEST_CELLS, round(crop.width * crop.height * (_CELLS_A_LETTER / letter) ** 2))))

    def read(self, crop: Image.Image) -> tuple[str, float]:
        """Text in reading order and the average confidence of its characters."""
        return _told(self.letters(crop))


# One balloon does not keep all threads of the session busy. Three at a time take
# 60 % of the time.
_balloons = ThreadPoolExecutor(max_workers=min(3, max(1, (os.cpu_count() or 2) // 4)), thread_name_prefix="balloons")
_shared: SpeechReader | None = None
_lock = threading.Lock()


def installed() -> bool:
    directory = default_model_dir()
    return (directory / MODEL_FILENAME).is_file() and (directory / VOCABULARY_FILENAME).is_file()


def shared_reader() -> SpeechReader:
    """Consecutive pages share one reader until the idle release drops it."""
    global _shared
    with _lock:
        if _shared is None:
            _shared = SpeechReader(default_model_dir())
        return _shared


def release_shared_reader() -> None:
    global _shared
    with _lock:
        loaded, _shared = _shared is not None, None
    if loaded:
        gc.collect()


def _carried_hints(region: OCRRegion, text: str) -> list[ReadingHint]:
    """Keep name readings with the name as it is spelled in the new text."""
    before = [name for name, _, _ in find_names(region.source_text)]
    after = [name for name, _, _ in find_names(text)]
    hints = []
    for hint in region.reading_hints:
        name = hint.base_text
        if name not in text:
            if name not in before or len(before) != len(after):
                continue
            name = after[before.index(name)]
            if not plausible(name, hint.reading):
                continue
        hints.append(hint.model_copy(update={"base_text": name}))
    return hints


Outlines = tuple[tuple[tuple[float, float], ...], ...]


def _outlines(region: OCRRegion) -> Outlines:
    from app.ocr.detector import source_polygons

    return tuple(tuple((float(x), float(y)) for x, y in polygon) for polygon in source_polygons(region) if len(polygon) >= 3)


# So much of a letter of another dialogue can be read as one of this.
_PART_OF_LETTER = 0.4


def _foreign(region: OCRRegion, others: list[OCRRegion]) -> Outlines:
    """Lines of other dialogues that reach into the box of this one."""
    box = region.box
    found = []
    for other in others:
        if other is region:
            continue
        for outline in _outlines(other):
            xs, ys = zip(*outline)
            part = _PART_OF_LETTER * min(max(xs) - min(xs), max(ys) - min(ys))
            if (min(max(xs), box.x + box.width) - max(min(xs), box.x) > part
                    and min(max(ys), box.y + box.height) - max(min(ys), box.y) > part):
                found.append(outline)
    return tuple(found)


def _without(crop: Image.Image, bounds: tuple[int, int, int, int], own: Outlines, foreign: Outlines) -> Image.Image:
    """The crop with the lines of other dialogues painted over, but not its own."""
    mask = Image.new("L", crop.size, 0)
    draw = ImageDraw.Draw(mask)
    for outlines, value in ((foreign, 255), (own, 0)):
        for outline in outlines:
            draw.polygon([(x - bounds[0], y - bounds[1]) for x, y in outline], fill=value, outline=value)
    if not mask.getbbox():
        return crop
    pixels, covered = np.array(crop), np.asarray(mask) > 0
    colors, counts = np.unique(pixels[covered] // 16, axis=0, return_counts=True)
    paper = (pixels[covered] // 16 == colors[counts.argmax()]).all(axis=1)
    pixels[covered] = np.median(pixels[covered][paper], axis=0).astype(np.uint8)
    return Image.fromarray(pixels)


def has_mixed_columns(regions: list[OCRRegion]) -> bool:
    """Whether a vertical Japanese text has Latin letters in it."""
    return any(region.orientation == "vertical" and _JAPANESE.search(region.source_text) and _LETTER.search(region.source_text)
               for region in regions)


class PageReading:
    """Reads the balloons of one page, each distinct crop only once.

    The GPU still looks for missed text after most balloons are known. Reading
    those meanwhile leaves only the changed ones for the end.
    """

    def __init__(self, reader: SpeechReader, image: Image.Image) -> None:
        self.reader = reader
        self.image = image.convert("RGB")
        self._read: dict[tuple, tuple[str, float]] = {}
        self._letters: dict[tuple, list[Glyph]] = {}
        self._finishing = threading.Event()

    def _bounds(self, region: OCRRegion) -> tuple[int, int, int, int]:
        # A wider crop reads worse: it lets in neighbouring art and dialogue.
        box = region.box
        return (max(0, math.floor(box.x)), max(0, math.floor(box.y)),
                min(self.image.width, math.ceil(box.x + box.width)), min(self.image.height, math.ceil(box.y + box.height)))

    def _text(self, region: OCRRegion, others: list[OCRRegion]) -> tuple[str, float]:
        return self._crop(self._bounds(region), _outlines(region), _foreign(region, others))

    def letters(self, region: OCRRegion, regions: list[OCRRegion]) -> tuple[list[Glyph], tuple[int, int]] | None:
        """The characters of a text that was read, and the corner of the page they are counted from."""
        bounds, foreign = self._bounds(region), _foreign(region, regions)
        letters = self._letters.get((bounds, _outlines(region), foreign) if foreign else bounds)
        return (letters, bounds[:2]) if letters else None

    def _crop(self, bounds: tuple[int, int, int, int], own: Outlines = (), foreign: Outlines = ()) -> tuple[str, float]:
        if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            return "", 0.0
        key = (bounds, own, foreign) if foreign else bounds
        if key not in self._read:
            crop = self.image.crop(bounds)
            letters = self.reader.letters(_without(crop, bounds, own, foreign) if foreign else crop)
            self._read[key], self._letters[key] = _told(letters), letters
        return self._read[key]

    def read_whole(self, region: OCRRegion, column: OCRRegion, regions: list[OCRRegion]) -> OCRRegion | None:
        """``region`` with the column that was found together with a part of it, if both read as one text."""
        from app.ocr.detector import source_polygons

        a, b = region.box, column.box
        left, top = min(a.x, b.x), min(a.y, b.y)
        whole = region.model_copy(update={
            "box": Box(x=left, y=top, width=max(a.x + a.width, b.x + b.width) - left, height=max(a.y + a.height, b.y + b.height) - top),
            "source_polygons": [*source_polygons(region), *source_polygons(column)]})
        text, confidence = self._text(whole, [other for other in regions if other is not region and other is not column])
        text = normalize(text).translate(_MARKS).strip()
        if confidence < MINIMUM_CONFIDENCE or region.source_text not in text or len(_JAPANESE.findall(text)) <= len(_JAPANESE.findall(region.source_text)):
            return None
        return whole.model_copy(update={"source_text": text, "confidence": confidence, "reading_hints": _carried_hints(region, text)})

    def read_crop(self, bounds: tuple[int, int, int, int]) -> tuple[str, float]:
        """Text of a part of the page, spelled like the dialogue."""
        text, confidence = self._crop(bounds)
        return normalize(text).translate(_MARKS).strip(), confidence

    def read_crops(self, places: list[tuple[int, int, int, int]]) -> list[tuple[str, float]]:
        return list(_balloons.map(self.read_crop, places))

    def read_ahead(self, regions: list[OCRRegion]) -> None:
        def read(region: OCRRegion) -> None:
            if not self._finishing.is_set():
                self._text(region, regions)

        list(_balloons.map(read, regions))

    def stop_reading_ahead(self) -> None:
        self._finishing.set()

    def finish(self, regions: list[OCRRegion]) -> list[OCRRegion]:
        result = []
        for region, (text, confidence) in zip(regions, _balloons.map(lambda region: self._text(region, regions), regions)):
            text = normalize(text).translate(_MARKS).strip()
            if confidence < MINIMUM_CONFIDENCE or not _JAPANESE.search(text):
                result.append(region)
                continue
            result.append(region.model_copy(update={
                "source_text": text, "script_candidate": "japanese" if re.search(r"[ぁ-んァ-ヶ]", text) else "cjk",
                "reading_hints": _carried_hints(region, text)}))
        return result
