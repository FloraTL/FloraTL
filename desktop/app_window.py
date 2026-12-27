"""The window itself. The only file that knows pywebview."""
from __future__ import annotations

import ctypes
import os
from collections.abc import Callable
from ctypes import wintypes
from pathlib import Path

# The page is simple, and the graphics memory belongs to the models.
os.environ.setdefault("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", "--disable-gpu")
SIZE, SMALLEST = (1040, 740), (720, 640)


class WindowUnavailable(RuntimeError):
    """This PC lacks the WebView2 runtime or .NET Framework 4.6.2."""


def open_window(title: str, page: Path, api: object, *, test: Callable[[object], None] | None = None) -> None:
    """Show the page until the user closes the window.

    ``test`` runs in its own thread with a window that never covers anything:
    outside the screen and without the focus.
    """
    try:
        import webview
        from webview.platforms import winforms
    except Exception as error:
        raise WindowUnavailable(str(error)) from error
    if not winforms.is_chromium:
        raise WindowUnavailable("WebView2")
    place = {"x": -8000, "y": 100, "focus": False} if test else {}
    window = webview.create_window(
        title, str(page), js_api=api, width=SIZE[0], height=SIZE[1], min_size=SMALLEST, background_color="#1d6a53", **place)

    def check() -> None:
        try:
            window.events.loaded.wait(30)
            test(window)
        finally:
            window.destroy()

    webview.start(check if test else None, gui="edgechromium", private_mode=True)


def choose_file(save_as: str = "", kinds: str = "JSON (*.json)") -> Path | None:
    """Ask for a file to open, or where to write ``save_as``; None when the user cancels."""
    import webview
    chosen = webview.windows[0].create_file_dialog(
        webview.FileDialog.SAVE if save_as else webview.FileDialog.OPEN, save_filename=save_as, file_types=(kinds,))
    return Path(chosen if isinstance(chosen, str) else chosen[0]) if chosen else None


def show_existing(title: str) -> bool:
    """Bring the window of the running program to the front."""
    user32 = ctypes.WinDLL("user32")
    user32.FindWindowW.restype = wintypes.HWND
    user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    for name in ("IsIconic", "SetForegroundWindow"):
        getattr(user32, name).argtypes = [wintypes.HWND]
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    window = user32.FindWindowW(None, title)
    if not window:
        return False
    if user32.IsIconic(window):
        user32.ShowWindow(window, 9)  # SW_RESTORE
    user32.SetForegroundWindow(window)
    return True


def show_error(title: str, text: str) -> None:
    ctypes.windll.user32.MessageBoxW(None, text, title, 0x10)
