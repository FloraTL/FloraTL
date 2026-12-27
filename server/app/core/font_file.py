"""What a TrueType or OpenType file says about itself, read without a font library."""
from __future__ import annotations

import struct
from dataclasses import dataclass

HANGUL = range(0xAC00, 0xD7A4)
# What translations use besides syllables. Other characters come from the usual font without a word.
MARKS = "ㄱㅋㅎㅏㅠ0123456789ABCXYZabcxyz.,!?~…"


@dataclass(frozen=True)
class FontFile:
    family: str
    style: str
    licence: str
    # The maker allows it only as an installed font, not handed over by a program.
    installed_only: bool
    weights: tuple[int, int]
    ascent: float
    descent: float
    letters: frozenset[int]

    @property
    def missing_syllables(self) -> int:
        return sum(code not in self.letters for code in HANGUL)

    @property
    def missing_marks(self) -> str:
        return "".join(mark for mark in MARKS if ord(mark) not in self.letters)


def _numbers(data: bytes, kind: str, at: int, count: int = 1) -> tuple[int, ...]:
    return struct.unpack_from(f">{count}{kind}", data, at)


def _names(data: bytes, at: int) -> dict[int, str]:
    _, count, texts = _numbers(data, "H", at, 3)
    names: dict[int, str] = {}
    for index in range(count):
        platform, _, language, name, length, offset = _numbers(data, "H", at + 6 + 12 * index, 6)
        if platform == 3 and (language == 0x409 or name not in names):
            start = at + texts + offset
            names[name] = data[start:start + length].decode("utf-16-be", "replace").strip("\0 ")
    return names


def _segments(data: bytes, at: int) -> set[int]:
    """Character map format 4: the first 65,536 characters."""
    count = _numbers(data, "H", at + 6)[0] // 2
    ends, starts = _numbers(data, "H", at + 14, count), _numbers(data, "H", at + 16 + 2 * count, count)
    deltas, offsets = _numbers(data, "H", at + 16 + 4 * count, count), _numbers(data, "H", at + 16 + 6 * count, count)
    found = set()
    for index, (start, end, delta, offset) in enumerate(zip(starts, ends, deltas, offsets)):
        if start > end:
            continue
        codes = range(start, min(end, 0xFFFE) + 1)
        if not offset:
            found.update(code for code in codes if (code + delta) & 0xFFFF)
            continue
        glyphs = _numbers(data, "H", at + 16 + 6 * count + 2 * index + offset, len(codes)) if len(codes) else ()
        found.update(code for code, glyph in zip(codes, glyphs) if glyph and (glyph + delta) & 0xFFFF)
    return found


def _groups(data: bytes, at: int) -> set[int]:
    """Character map format 12: every character."""
    found: set[int] = set()
    for index in range(min(_numbers(data, "I", at + 12)[0], 0x20000)):
        start, end, glyph = _numbers(data, "I", at + 16 + 12 * index, 3)
        if start <= end <= 0x10FFFF:
            found.update(range(start if glyph else start + 1, end + 1))
    return found


def _letters(data: bytes, at: int) -> set[int]:
    letters: set[int] = set()
    for index in range(_numbers(data, "H", at + 2)[0]):
        platform, _, high, low = _numbers(data, "H", at + 4 + 8 * index, 4)
        table = at + (high << 16 | low)
        if platform in (0, 3):
            kind = _numbers(data, "H", table)[0]
            letters |= _segments(data, table) if kind == 4 else _groups(data, table) if kind == 12 else set()
    return letters


def _weights(data: bytes, tables: dict[bytes, int]) -> tuple[int, int]:
    if b"fvar" in tables:
        at = tables[b"fvar"]
        axes, _, count, size = _numbers(data, "H", at + 4, 4)
        for index in range(count):
            start = at + axes + size * index
            if data[start:start + 4] == b"wght":
                low, _, high = _numbers(data, "i", start + 4, 3)
                return low >> 16, high >> 16
    weight = _numbers(data, "H", tables[b"OS/2"] + 4)[0]
    return weight, weight


def read_font(data: bytes) -> FontFile:
    """Raises ValueError for anything but one whole TTF or OTF font."""
    if data[:4] not in (b"\0\1\0\0", b"OTTO", b"true"):
        raise ValueError("Not a TrueType or OpenType font")
    try:
        tables = {}
        for index in range(_numbers(data, "H", 4)[0]):
            tag, _, offset, length = struct.unpack_from(">4sIII", data, 12 + 16 * index)
            if offset + length > len(data):
                raise ValueError("The font file is cut off")
            tables[tag] = offset
        names, unit = _names(data, tables[b"name"]), _numbers(data, "H", tables[b"head"] + 18)[0]
        ascent, descent = _numbers(data, "h", tables[b"hhea"] + 4, 2)
        letters = _letters(data, tables[b"cmap"])
        family = names.get(16) or names.get(1) or ""
        if not (family and unit and letters):
            raise ValueError("The font has no name or no letters")
        return FontFile(family, names.get(17) or names.get(2) or "", names.get(13) or names.get(0) or "",
                        _numbers(data, "H", tables[b"OS/2"] + 8)[0] & 0xF == 2, _weights(data, tables), ascent / unit, -descent / unit, frozenset(letters))
    except (struct.error, KeyError, IndexError) as exc:
        raise ValueError("Damaged font file") from exc
