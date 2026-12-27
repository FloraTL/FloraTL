"""The Korean fonts that are installed in Windows."""
from __future__ import annotations

import ctypes
from ctypes import wintypes

HANGUL_CHARSET = 129


class LogFont(ctypes.Structure):
    _fields_ = [(name, wintypes.LONG) for name in ("height", "width", "escapement", "orientation", "weight")] + [
        (name, wintypes.BYTE) for name in ("italic", "underline", "strike_out", "charset", "out_precision", "clip_precision", "quality", "pitch")
    ] + [("face", wintypes.WCHAR * 32)]


def korean_fonts() -> list[str]:
    gdi, user = ctypes.WinDLL("gdi32"), ctypes.WinDLL("user32")
    found: set[str] = set()

    @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.POINTER(LogFont), ctypes.c_void_p, wintypes.DWORD, wintypes.LPARAM)
    def add(font, _metrics, _kind, _value):
        found.add(font.contents.face)
        return 1

    user.GetDC.argtypes, user.GetDC.restype = [wintypes.HWND], wintypes.HDC
    user.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    gdi.EnumFontFamiliesExW.argtypes = [wintypes.HDC, ctypes.POINTER(LogFont), type(add), wintypes.LPARAM, wintypes.DWORD]
    gdi.CreateFontIndirectW.argtypes, gdi.CreateFontIndirectW.restype = [ctypes.POINTER(LogFont)], wintypes.HFONT
    gdi.SelectObject.argtypes, gdi.SelectObject.restype = [wintypes.HDC, wintypes.HGDIOBJ], wintypes.HGDIOBJ
    gdi.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi.GetGlyphIndicesW.argtypes = [wintypes.HDC, wintypes.LPCWSTR, ctypes.c_int, ctypes.POINTER(wintypes.WORD), wintypes.DWORD]
    screen = user.GetDC(None)
    charset = ctypes.c_byte(HANGUL_CHARSET).value

    def writes_korean(name: str) -> bool:
        # Some fonts claim the character set and draw empty boxes.
        font = gdi.CreateFontIndirectW(LogFont(charset=charset, face=name))
        before, glyphs = gdi.SelectObject(screen, font), (wintypes.WORD * 3)()
        gdi.GetGlyphIndicesW(screen, "가한글", 3, glyphs, 1)
        gdi.SelectObject(screen, before)
        gdi.DeleteObject(font)
        return 0xFFFF not in glyphs

    try:
        gdi.EnumFontFamiliesExW(screen, LogFont(charset=charset), add, 0, 0)
        # Names with @ are the same fonts lying on their side, for vertical text.
        return sorted(name for name in found if name and not name.startswith("@") and writes_korean(name))
    finally:
        user.ReleaseDC(None, screen)
