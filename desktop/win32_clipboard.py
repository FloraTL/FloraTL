"""Puts text on the clipboard. clip.exe would leave a byte order mark in front of it, which Chrome takes for a part of the path."""
from __future__ import annotations

import ctypes
import time
from ctypes import wintypes

UNICODE_TEXT = 13
MOVEABLE = 0x0002
# Another program may be reading the clipboard at this moment.
ATTEMPTS = 20

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)


def _declare(library, name: str, result, *arguments) -> None:
    function = getattr(library, name)
    function.restype, function.argtypes = result, list(arguments)


_declare(_user32, "CreateWindowExW", wintypes.HWND, wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD, *[ctypes.c_int] * 4,
         wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID)
_declare(_user32, "DestroyWindow", wintypes.BOOL, wintypes.HWND)
_declare(_user32, "OpenClipboard", wintypes.BOOL, wintypes.HWND)
_declare(_user32, "EmptyClipboard", wintypes.BOOL)
_declare(_user32, "SetClipboardData", wintypes.HANDLE, wintypes.UINT, wintypes.HANDLE)
_declare(_user32, "CloseClipboard", wintypes.BOOL)
_declare(_kernel32, "GlobalAlloc", wintypes.HGLOBAL, wintypes.UINT, ctypes.c_size_t)
_declare(_kernel32, "GlobalLock", wintypes.LPVOID, wintypes.HGLOBAL)
_declare(_kernel32, "GlobalUnlock", wintypes.BOOL, wintypes.HGLOBAL)
_declare(_kernel32, "GlobalFree", wintypes.HGLOBAL, wintypes.HGLOBAL)


def copy_text(value: str) -> None:
    # Only a window can own what is on the clipboard. This one is never shown.
    window = _user32.CreateWindowExW(0, "STATIC", None, 0, 0, 0, 0, 0, None, None, None, None)
    if not window:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        for attempt in range(ATTEMPTS):
            if _user32.OpenClipboard(window):
                break
            time.sleep(0.05)
        else:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            _put(value.encode("utf-16-le") + b"\0\0")
        finally:
            _user32.CloseClipboard()
    finally:
        _user32.DestroyWindow(window)


def _put(data: bytes) -> None:
    memory = _kernel32.GlobalAlloc(MOVEABLE, len(data))
    if not memory:
        raise ctypes.WinError(ctypes.get_last_error())
    ctypes.memmove(_kernel32.GlobalLock(memory), data, len(data))
    _kernel32.GlobalUnlock(memory)
    # From here on the memory belongs to Windows, unless it was refused.
    if not _user32.EmptyClipboard() or not _user32.SetClipboardData(UNICODE_TEXT, memory):
        error = ctypes.get_last_error()
        _kernel32.GlobalFree(memory)
        raise ctypes.WinError(error)
