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

from app.models.schemas import Box, OCRRegion
from app.ocr.latin_lines import LEGIBLE, is_latin_page
from app.ocr.overlay_background import OverlayBackgroundClassifier
from app.ocr.parallel import for_each
from app.ocr.text_layout import balloon_area, letter_size
from app.ocr.text_replacement import _caption_around, _region_background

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
