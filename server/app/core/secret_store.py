"""Logins and keys, encrypted by Windows for the user's own account.

Another account or another PC cannot open the files. A program that runs under
the same account could, so nothing here protects against that.
"""
from __future__ import annotations

import ctypes
import json
import logging
import threading
from ctypes import wintypes
from pathlib import Path

logger = logging.getLogger(__name__)

NO_WINDOW = 1  # CRYPTPROTECT_UI_FORBIDDEN
PURPOSE = b"web-image-translator"


class _Blob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_char))]


def _blob(data: bytes) -> _Blob:
    return _Blob(len(data), ctypes.cast(ctypes.create_string_buffer(data, len(data)), ctypes.POINTER(ctypes.c_char)))


def _windows(function: str, data: bytes) -> bytes:
    given, purpose, result = _blob(data), _blob(PURPOSE), _Blob()
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    if not getattr(crypt32, function)(ctypes.byref(given), None, ctypes.byref(purpose), None, None, NO_WINDOW, ctypes.byref(result)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        free = ctypes.WinDLL("kernel32").LocalFree
        free.argtypes = [ctypes.c_void_p]
        free(result.data)


class SecretStore:
    """One encrypted file for each service. The values are never logged."""

    def __init__(self, folder: Path):
        self.folder = folder
        self._known: dict[str, dict] = {}
        self._lock = threading.Lock()

    def _path(self, name: str) -> Path:
        return self.folder / f"{name}.bin"

    def read(self, name: str) -> dict:
        """Empty without a file, and also when Windows cannot open it."""
        with self._lock:
            if name not in self._known:
                value = {}
                try:
                    value = json.loads(_windows("CryptUnprotectData", self._path(name).read_bytes()))
                except FileNotFoundError:
                    pass
                except (OSError, ValueError):
                    logger.warning("The saved login or key for %s cannot be opened", name)
                self._known[name] = value if isinstance(value, dict) else {}
            return dict(self._known[name])

    def write(self, name: str, value: dict) -> None:
        with self._lock:
            self.folder.mkdir(parents=True, exist_ok=True)
            temporary = self._path(name).with_suffix(".tmp")
            temporary.write_bytes(_windows("CryptProtectData", json.dumps(value).encode()))
            temporary.replace(self._path(name))
            self._known[name] = dict(value)

    def delete(self, name: str) -> None:
        with self._lock:
            self._path(name).unlink(missing_ok=True)
            self._known[name] = {}
