"""The graphics cards as Windows lists them (DXGI). Needs no program of the card's maker."""
from __future__ import annotations

import ctypes
import uuid
from ctypes import wintypes
from dataclasses import dataclass

AMD = 0x1002


@dataclass(frozen=True)
class Adapter:
    name: str
    vendor: int
    mib: int


class _Description(ctypes.Structure):
    _fields_ = [("name", wintypes.WCHAR * 128), ("vendor", wintypes.UINT), ("device", wintypes.UINT), ("subsystem", wintypes.UINT),
                ("revision", wintypes.UINT), ("dedicated_video", ctypes.c_size_t), ("dedicated_system", ctypes.c_size_t),
                ("shared", ctypes.c_size_t), ("luid", ctypes.c_byte * 8)]


def _call(item: ctypes.c_void_p, index: int, *arguments) -> int:
    """Call the COM method at this place in the object's table."""
    table = ctypes.cast(item, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    method = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *[type(value) for value in arguments])(table[index])
    return method(item, *arguments)


def list_adapters() -> list[Adapter]:
    """Only cards that are there now; the registry also keeps removed ones."""
    release, enumerate_adapters, describe = 2, 7, 8
    adapters, factory = [], ctypes.c_void_p()
    identity = (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID("7b7166ec-21c7-44ae-b21a-c9ae321ae369").bytes_le)
    if ctypes.WinDLL("dxgi").CreateDXGIFactory(ctypes.byref(identity), ctypes.byref(factory)) != 0:
        return adapters
    try:
        for index in range(16):
            adapter = ctypes.c_void_p()
            if _call(factory, enumerate_adapters, wintypes.UINT(index), ctypes.pointer(adapter)) != 0:
                break
            try:
                description = _Description()
                if _call(adapter, describe, ctypes.pointer(description)) == 0:
                    adapters.append(Adapter(description.name, description.vendor, description.dedicated_video >> 20))
            finally:
                _call(adapter, release)
    finally:
        _call(factory, release)
    return adapters
