"""Which writing outside the balloons is worth a translation.

Restoring the artwork behind a text takes seconds, a balloon milliseconds. Sound
effects and signs are translated, but not patterns that were taken for letters
or writing that is tiny beside the dialogue. In doubt a text is translated: a
line of dialogue that stays foreign is worse than a second of waiting.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from statistics import median

import cv2
import numpy as np
from PIL import Image

from app.core.kana import hiragana
from app.models.schemas import Box, OCRRegion
from app.ocr.latin_lines import LEGIBLE, is_latin_page
from app.ocr.overlay_background import OverlayBackgroundClassifier
from app.ocr.parallel import for_each
from app.ocr.text_layout import balloon_area, filled, letter_size
from app.ocr.text_replacement import _caption_around, _region_background
from app.translators.sounds import is_listed

logger = logging.getLogger(__name__)

ALL, LARGE = "all", "large"
# In sizes of the usual dialogue. On 64 pages patterns and pieces reached 0.46,
# and the smallest dialogue outside a white balloon had 0.54.
TINY = 0.5
# Fewer texts than this do not tell what is usual on a page.
FEWEST = 3
# Larger lettering on plain ground is a sound effect rather than narration.
NARRATION = 1.3
# How much of the edge around a text has one colour, give or take, on plain ground.
PLAIN, SAME_COLOR = 0.75, 16

# A sound effect has at most this many letters.
LONGEST_SOUND = 10
_NOT_LETTERS = re.compile(r"[^\wー]|_")
_KANA, _KATAKANA = re.compile(r"[ぁ-んァ-ヶー]+"), re.compile(r"[ァ-ヶー]+")

# ``ぽつーん``, ``どよーん``: a long vowel before the last ん. ``ごめーん``, ``りんさーん`` and ``だもーん`` are said.
_LONG_SOUND = re.compile(r"(?!ごめ|すま|あか|[ぁ-ん]*[さくゃも]ー)[ぁ-ん]{1,3}ー+んっ?")
# Voices: ``はっ``, ``ふふ``, ``あはは``. They may stand in any balloon, also in a spiky one.
_VOICE = re.compile(r"[あ-おは-ほん]")
# The balloon of a sound is round and smooth. White ground between the lines of the artwork is not.
# So much of the smallest shape without dents around it, and so round beside an oval of its length.
WITHOUT_DENTS, ROUND = 0.9, 0.8
# A wall or a floor that fills its frame is ground as well.
FULL_FRAME = 0.95

# Words such as TV and SNS are the same in Korean. Most have no vowel; sounds
# without one repeat a letter, as in ZZZ. The rest is listed.
_CAPITALS = re.compile(r"(?=.*[A-Z])[A-Z0-9]{2,4}")
_VOWEL, _REPEATED = re.compile(r"[AEIOUY]"), re.compile(r"([A-Z])\1")
_COMMON = frozenset(
    "AED AI AM API AR ATM AV CCTV CEO CIA DIY DNA EU FBI GPA HDMI ID IQ IT KO LED NASA OK OS OST SIM SOS SUV UFO UI UN URL USA USB UV VIP"
    .split())
# Sounds, and words that mean nothing or something else in Korean.
_TRANSLATED = frozenset("CM DK HMPH JC JK JS PFT PSST TSK".split())


def is_abbreviation(text: str) -> bool:
    """Whether a text consists only of abbreviations that nobody translates."""
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", text).replace("〇", "O").replace("○", "O"))
    return bool(words) and all(
        word in _COMMON or (_CAPITALS.fullmatch(word) is not None and word not in _TRANSLATED
                            and not _VOWEL.search(word) and not _REPEATED.search(word))
        for word in words)


def without_abbreviations(regions: list[OCRRegion], image: Image.Image) -> list[OCRRegion]:
    """Leave a lone ``TV`` or ``SNS`` as it is drawn on pages in another script."""
    short = {region.id for region in regions if is_abbreviation(region.source_text)}
    if not short or is_latin_page(regions):
        return regions
    classifier = OverlayBackgroundClassifier(image)
    classifier.texts = regions
    papers = {_region_background(region, classifier).component_id for region in regions if region.id not in short} - {None}

    def beside_other_text(box: Box) -> bool:
        # A balloon is painted over as a whole, so a word in it goes with the rest.
        around = classifier.labels[max(0, int(box.y)):int(box.y + box.height) + 1, max(0, int(box.x)):int(box.x + box.width) + 1]
        return not papers.isdisjoint(np.unique(around).tolist())

    return [region for region in regions if region.id not in short or beside_other_text(region.box)]


def _has_paper(region: OCRRegion, classifier: OverlayBackgroundClassifier, pixels: np.ndarray) -> bool:
    """Whether the text stands in a balloon or a box of its own."""
    try:
        return (balloon_area(region, _region_background(region, classifier).component_id, classifier) is not None
                or _caption_around(region, pixels) is not None)
    except (cv2.error, ValueError, OverflowError):
        # One odd outline must not cost the page; the text is translated as before.
        logger.exception("Could not look for the balloon of %s", region.id)
        return True


def _on_plain_ground(region: OCRRegion, pixels: np.ndarray) -> bool:
    box, edge = region.box, max(2, round(letter_size(region) / 8))
    left, top, right, bottom = int(box.x), int(box.y), int(box.x + box.width), int(box.y + box.height)
    y, x = max(0, top - edge), max(0, left - edge)
    around = pixels[y:bottom + edge, x:right + edge].astype(np.int16)
    ring = np.ones(around.shape[:2], dtype=bool)
    ring[max(0, top) - y:bottom - y, max(0, left) - x:right - x] = False
    if not ring.any():
        return False
    colors = around[ring]
    return float((np.abs(colors - np.median(colors, axis=0)).max(axis=1) <= SAME_COLOR).mean()) >= PLAIN


def is_sound(text: str) -> bool:
    """Whether a text reads like a sound: ``ドキドキ``, ``ざわ``, ``ばっ``, ``じー``, ``ぽつーん``."""
    if _is_surely_sound(text):
        return True
    word = _NOT_LETTERS.sub("", unicodedata.normalize("NFKC", text))
    if not word or len(word) > LONGEST_SOUND or not _KANA.fullmatch(word):
        return False
    half = len(word) // 2
    return (_KATAKANA.fullmatch(word) is not None or word[-1] in "っーん" and len(word) <= 3
            or len(word) >= 4 and word[:half] == word[half:2 * half] or len(word) <= 2)


def _is_surely_sound(text: str) -> bool:
    """Whether a text is nothing but sounds that are no words: ``ぽつーん…``, ``ぴたり``, ``ばたん…はっ``."""
    parts = [part for part in re.split(r"[^\wー]+|_+", unicodedata.normalize("NFKC", text)) if part]
    return bool(parts) and (is_listed(text) or all(is_listed(part) or _LONG_SOUND.fullmatch(part) for part in parts))


def _is_open_ground(paper: np.ndarray) -> bool:
    """Whether the white around a sound is a part of the artwork rather than a balloon."""
    contours, _ = cv2.findContours(filled(paper.astype(np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=cv2.contourArea, default=None)
    if outline is None or len(outline) < 5:
        return False
    area, (_, _, width, height) = cv2.contourArea(outline), cv2.boundingRect(outline)
    around = cv2.arcLength(cv2.approxPolyDP(outline, 1.5, True), True)
    # Ramanujan's length of an oval.
    oval = np.pi / 2 * (3 * (width + height) - np.sqrt((3 * width + height) * (width + 3 * height)))
    roundness = (area / around ** 2) / (np.pi / 4 * width * height / oval ** 2)
    return bool(area < WITHOUT_DENTS * cv2.contourArea(cv2.convexHull(outline)) or roundness < ROUND or area > FULL_FRAME * width * height)


def without_sounds(regions: list[OCRRegion], image: Image.Image) -> list[OCRRegion]:
    """Leave the sound effects on the artwork of a Japanese page as they are drawn.

    Anything that may be a word stays: a line of dialogue or a sign says something, wherever it is written.
    """
    sure = {region.id for region in regions if _is_surely_sound(region.source_text)}
    sounds = [region for region in regions if is_sound(region.source_text)]
    if not sounds or is_latin_page(regions):
        return regions
    classifier, pixels = OverlayBackgroundClassifier(image), np.asarray(image.convert("RGB"))
    classifier.texts = [*(region for region in regions if region not in sounds), *sounds]

    def is_spoken(region: OCRRegion) -> bool:
        if not _has_paper(region, classifier, pixels):
            return False
        if region.id not in sure or _VOICE.match(hiragana(region.source_text)):
            return True
        found = balloon_area(region, _region_background(region, classifier).component_id, classifier)
        return found is None or not _is_open_ground(found[0])

    drawn = {region.id for region, spoken in zip(sounds, for_each(is_spoken, sounds)) if not spoken}
    return [region for region in regions if region.id not in drawn]


def without_background(regions: list[OCRRegion], image: Image.Image, wanted: str) -> list[OCRRegion]:
    """Leave out the texts that stay as they are drawn."""
    if wanted == ALL or not regions:
        return regions
    latin = is_latin_page(regions)
    classifier, pixels = OverlayBackgroundClassifier(image, cut_tails=latin), np.asarray(image.convert("RGB"))
    classifier.texts = [] if latin else regions
    papers = for_each(lambda region: _has_paper(region, classifier, pixels), regions)
    spoken = {region.id for region, has_paper in zip(regions, papers) if has_paper}
    sizes = [letter_size(region) for region in regions if region.id in spoken]
    usual = median(sizes) if len(sizes) >= FEWEST else None

    def is_wanted(region: OCRRegion) -> bool:
        tiny = usual is not None and letter_size(region) < TINY * usual
        # The gap between the lines of a pattern looks like paper as well.
        if not latin and region.script_candidate == "latin" and region.confidence < LEGIBLE and (tiny or region.id not in spoken):
            return False
        if region.id in spoken:
            return True
        if tiny or wanted == LARGE:
            return not tiny
        return (usual is None or letter_size(region) <= NARRATION * usual) and _on_plain_ground(region, pixels)

    return [region for region in regions if is_wanted(region)]
