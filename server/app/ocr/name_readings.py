"""Read the small ruby beside names with the recognizer that is already loaded.

Ruby is about ten pixels wide, so a single reading is often wrong in one kana.
Each name is read twice, as printed and with its kana set side by side: the two
views fail on different kana, and the name glossary later takes the majority.
"""
import asyncio
import logging
import math
import re

from PIL import Image, ImageEnhance

from app.core.names import find_names, normalize
from app.models.schemas import OCRRegion, ReadingHint

logger = logging.getLogger(__name__)
KANA = re.compile(r'[ぁ-んァ-ンー]{1,24}')
_INK = 150
_MINIMUM_CONFIDENCE = 0.5


def plausible(name: str, reading: str) -> bool:
    """A name kanji is read with at least one and hardly ever over four kana."""
    return bool(KANA.fullmatch(reading)) and len(name) <= len(reading) <= 4 * len(name) + 1


def _runs(flags) -> list[tuple[int, int]]:
    """Start and end of every stretch of true values."""
    runs, start = [], None
    for index, flag in enumerate([*flags, False]):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            runs.append((start, index))
            start = None
    return runs


def _ruby_strip(gray, region: OCRRegion, start: int, end: int) -> tuple[tuple[int, int, int, int], tuple[int, int]] | None:
    """Bounds of the ruby beside characters ``start`` to ``end``, and the sides of the kanji."""
    box = region.box
    advance = box.height / max(1, len(region.source_text))
    if advance < 12:
        return None
    # Characters are square, so the advance also tells where the kanji end.
    # The box itself may or may not include the ruby.
    top = max(0, math.floor(box.y + (start - .3) * advance))
    bottom = min(gray.shape[0], math.ceil(box.y + (end + .3) * advance))
    left = max(0, math.floor(box.x - advance * .1))
    right = min(gray.shape[1], math.ceil(box.x + max(box.width, advance) + advance * .7))
    if bottom - top < 8 or right - left < advance:
        return None
    ink = gray[top:bottom, left:right] < _INK
    # A panel border or balloon outline crosses the whole crop.
    ink = ink & (ink.mean(axis=1) < .8)[:, None]
    columns = ink.sum(axis=0)
    # The kanji are the darkest block as wide as one character; the previous
    # line's ruby and artwork may lie to the left of them.
    size = round(advance * .95)
    last = min(len(columns), math.ceil(box.x + box.width - left) + 2) - size
    if last < 0:
        return None
    blocks = [int(columns[x:x + size].sum()) for x in range(last + 1)]
    first = next(x for x, block in enumerate(blocks) if block >= max(blocks) * .92)
    noise = round((bottom - top) * .05)
    low, high = first + round(advance * .8), min(len(columns) - 3, first + round(advance * 1.35))
    if high <= low:
        return None
    cut = min(range(low, high + 1), key=lambda x: (max(noise, int(columns[x])), x))
    if columns[cut] > noise + 1:
        return None
    pieces = _runs(columns[cut:min(len(columns), cut + math.ceil(advance * .85))] > noise)
    if not pieces:
        return None
    # A second gap leads to the next line of dialogue.
    x1, x2 = pieces[0]
    for a, b in pieces[1:]:
        if a - x2 > max(2, advance * .12) or b - x1 > advance * .68:
            break
        x2 = b
    x1, x2 = cut + x1, cut + x2
    if not advance * .2 <= x2 - x1 <= advance * .72:
        return None
    rows = ink[:, x1:x2].any(axis=1).nonzero()[0]
    y1, y2 = int(rows[0]), int(rows[-1]) + 1
    if y2 - y1 < (end - start) * advance * .3:
        return None
    return (left + x1, top + y1, left + x2, top + y2), (left + first, left + cut)


def _side_by_side(strip: Image.Image) -> Image.Image:
    """Lay vertically printed kana out in one horizontal line."""
    import numpy as np

    width = strip.width
    pieces: list[list[int]] = []
    for start, end in _runs((np.asarray(strip.convert('L')) < _INK).any(axis=1)):
        if pieces and end - pieces[-1][0] <= width:
            pieces[-1][1] = end
        else:
            pieces.append([start, end])
    tiles = [strip.crop((0, max(0, a - 1), width, min(strip.height, b + 1))) for a, b in pieces]
    if not tiles:
        return strip
    height = max(tile.height for tile in tiles) + 4
    line = Image.new('RGB', (sum(tile.width + 1 for tile in tiles) + 4, height), 'white')
    x = 2
    for tile in tiles:
        line.paste(tile, (x, (height - tile.height) // 2))
        x += tile.width + 1
    return line


def _enlarged(image: Image.Image) -> Image.Image:
    image = ImageEnhance.Contrast(image).enhance(2.5)
    return image.resize((image.width * 3, image.height * 3), Image.Resampling.LANCZOS)


def _continued(regions: list[OCRRegion], index: int) -> str:
    """The line's text and that of the next column, which may say that it ends in a name."""
    line = regions[index]
    advance = line.box.height / max(1, len(line.source_text))
    middle = line.box.x + line.box.width / 2
    following = [other for other in regions if other is not line and other.orientation == 'vertical'
                 and 0 < middle - (other.box.x + other.box.width / 2) <= 1.8 * max(advance, line.box.width)
                 and abs(other.box.y - line.box.y) <= 1.5 * advance]
    if not following:
        return line.source_text
    return line.source_text + max(following, key=lambda other: other.box.x + other.box.width / 2).source_text


def _annotated_part(name: str, top: float, advance: float, ruby: tuple[int, int]) -> str:
    """The kanji that have ruby beside them: 平助 of 宮木平助 when 宮木 has none."""
    y1, y2 = ruby
    # Ruby is centred on its kanji and may be a little shorter than they are.
    if len(name) < 3 or y2 - y1 >= .6 * len(name) * advance:
        return name
    beside = [index for index in range(len(name))
              if min(y2, top + (index + 1) * advance) - max(y1, top + index * advance) >= .35 * advance]
    return name[beside[0]:beside[-1] + 1] if beside else name


async def recover_name_readings(engine, image: Image.Image, regions: list[OCRRegion]) -> list[OCRRegion]:
    """Attach readings to the vertical lines that address or introduce someone by name."""
    from app.ocr.detector import _direct_text_recognition_model, _direct_text_result
    model = _direct_text_recognition_model(engine)
    names = [(index, name) for index, region in enumerate(regions) if region.orientation == 'vertical'
             for name in find_names(_continued(regions, index))
             if re.match(r'[一-龯]', name[0]) and name[2] <= len(region.source_text)]
    if model is None or not names:
        return regions
    try:
        import numpy as np

        gray = np.asarray(image.convert('L'))
        color = image.convert('RGB')
        found, inputs, broken = [], [], []
        for index, (name, start, end) in names:
            located = _ruby_strip(gray, regions[index], start, end)
            if located is None:
                continue
            strip, (left, right) = located
            x1, y1, x2, y2 = strip
            box, advance = regions[index].box, regions[index].box.height / max(1, len(regions[index].source_text))
            name = _annotated_part(name, box.y + start * advance, advance, (y1, y2))
            crop = color.crop((max(0, x1 - 1), max(0, y1 - 1), min(image.width, x2 + 1), min(image.height, y2 + 1)))
            found.append((index, name, strip))
            if len(name) == 1 and 0 < start <= 2 and regions[index].confidence < .9:
                # Ruby read as part of the line hides the first kanji of a name.
                line = color.crop((max(0, left - 2), max(0, math.floor(box.y) - 2), right, math.ceil(box.y + box.height) + 2))
                broken.append((len(found) - 1, line.transpose(Image.Transpose.ROTATE_90)))
            inputs += [np.asarray(_enlarged(crop.transpose(Image.Transpose.ROTATE_90))),
                       np.asarray(_enlarged(_side_by_side(crop)))]
        if not inputs:
            return regions
        values = await asyncio.to_thread(read_kana_candidates, model, inputs)
        lines = await asyncio.to_thread(lambda: list(model([np.asarray(line) for _, line in broken]))) if broken else []
    except (AttributeError, ImportError, TypeError, ValueError, RuntimeError):
        # Optional ruby discovery must not fail an otherwise valid page OCR.
        logger.exception('Could not read ruby beside names')
        return regions
    result, whole = list(regions), []
    for (number, _), value in zip(broken, lines):
        index, name, strip = found[number]
        text, confidence = _direct_text_result(value)
        repaired = [other for other, _, _ in find_names(text) if len(other) > 1 and other.endswith(name)]
        if repaired and confidence >= .8:
            result[index] = result[index].model_copy(update={'source_text': normalize(text), 'confidence': confidence})
            found[number] = (index, repaired[0], strip)
            whole.append(index)
    for number, (index, name, (x1, y1, x2, y2)) in enumerate(found):
        hints = []
        for value in values[2 * number:2 * number + 2]:
            reading, confidence = _direct_text_result(value)
            if confidence >= _MINIMUM_CONFIDENCE and plausible(name, reading):
                hints.append(ReadingHint(
                    base_text=name, reading=reading, confidence=confidence,
                    polygon=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]], source='fused_ruby'))
        if hints:
            result[index] = result[index].model_copy(update={
                'reading_hints': [*result[index].reading_hints, *hints]})
    # Pieces of a glyph that were read separately are part of the repaired line.
    return [region for index, region in enumerate(result) if index in whole or not any(
        _is_piece(region, result[line]) for line in whole)]


def _is_piece(region: OCRRegion, line: OCRRegion) -> bool:
    a, b = region.box, line.box
    return (len(region.source_text) == 1 and a.width < b.height / max(1, len(line.source_text)) * .6
            and a.x >= b.x - 2 and a.x + a.width <= b.x + b.width + 2 and a.y >= b.y - 2 and a.y + a.height <= b.y + b.height + 2)


def read_kana_candidates(model, inputs):
    """Recognize kana only, keeping the original probabilities."""
    import numpy as np
    if not all(hasattr(model, attr) for attr in ('pre_tfs', 'runner', 'post_op')):
        return list(model(inputs))
    chars = model.post_op.character
    allowed = np.array([i for i, c in enumerate(chars) if len(c) == 1 and ('ぁ' <= c <= 'ん' or 'ァ' <= c <= 'ン')])
    if not len(allowed):
        return []
    resized = model.pre_tfs['ReisizeNorm'](imgs=inputs)
    batch = model.pre_tfs['ToBatch'](imgs=resized)
    probs = model.runner(x=batch)[0]
    indices = probs.argmax(axis=2)
    kana = allowed[probs[:, :, allowed].argmax(axis=2)]
    blanks = indices == 0
    if ' ' in chars:
        blanks |= indices == chars.index(' ')
    selected = np.where(blanks, 0, kana)
    scores = np.take_along_axis(probs, selected[:, :, None], axis=2)[:, :, 0]
    values = model.post_op.decode(selected, scores, is_remove_duplicate=True)
    return [{'rec_text': text, 'rec_score': min(.85, float(confidence))} for text, confidence in values]
