"""Keep local models ready between consecutive pages, then free them when idle."""
from __future__ import annotations

import asyncio
import ctypes
import logging
import subprocess
import threading
from collections.abc import Awaitable, Callable

from app.core.local_model import SMALL_MODEL

logger = logging.getLogger(__name__)
# Measured on an 8 GB card, in MiB. When dedicated GPU memory runs out,
# Windows moves the translation model to system memory and generation drops from
# about 60 to 4 tokens per second, so every step checks what is really free.
TRANSLATION_MODEL_MIB = 3650
SMALL_TRANSLATION_MODEL_MIB = 1600
OCR_WEIGHTS_MIB = 500
OCR_PEAK_MIB = 1850
# With the second detector at its smaller size (see ocr/missing_text.py).
OCR_MINIMUM_MIB = 1100
RESERVE_MIB = 150


class _NvmlMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


_nvml_lock = threading.Lock()
_nvml: tuple[ctypes.CDLL, ctypes.c_void_p] | None = None


def _open_nvml() -> tuple[ctypes.CDLL, ctypes.c_void_p] | None:
    nvml, device = ctypes.CDLL("nvml.dll"), ctypes.c_void_p()
    if nvml.nvmlInit_v2():
        return None
    if nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(device)):
        nvml.nvmlShutdown()
        return None
    return nvml, device


def _nvml_free_mib() -> int | None:
    """Ask the driver directly; starting nvidia-smi takes 0.1 s each time.

    Opening the driver takes 15 ms and every page asks several times, so it stays open.
    """
    global _nvml
    with _nvml_lock:
        try:
            for _ in range(2):
                _nvml = _nvml or _open_nvml()
                if _nvml is None:
                    return None
                nvml, device = _nvml
                memory = _NvmlMemory()
                if not nvml.nvmlDeviceGetMemoryInfo(device, ctypes.byref(memory)):
                    return memory.free // 1024**2
                # The driver was updated or restarted meanwhile.
                nvml.nvmlShutdown()
                _nvml = None
        except (OSError, AttributeError):
            pass
        return None


def _query_free_gpu_mib() -> int | None:
    free = _nvml_free_mib()
    if free is not None:
        return free
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return int(float(result.stdout.splitlines()[0]))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


async def free_gpu_mib() -> int | None:
    return await asyncio.to_thread(_query_free_gpu_mib)


def translation_model_mib(name: str) -> int:
    return SMALL_TRANSLATION_MODEL_MIB if name == SMALL_MODEL.name else TRANSLATION_MODEL_MIB


def fits(free: int | None, needed: int) -> bool:
    return free is not None and free >= needed + RESERVE_MIB


class IdleReleaser:
    """Run ``release`` once no work has happened for ``delay`` seconds."""

    def __init__(self, delay: float, release: Callable[[], Awaitable[None]], is_active: Callable[[], bool],
                 is_wanted: Callable[[], bool] = lambda: True):
        self.delay = delay
        self._release = release
        self._is_active = is_active
        self._is_wanted = is_wanted
        self._task: asyncio.Task | None = None

    @property
    def pending(self) -> bool:
        return self._task is not None and not self._task.done()

    def touch(self) -> None:
        self.cancel()
        if not self._is_wanted():
            return  # The user keeps the models until translation is turned off.
        self._task = asyncio.create_task(self._wait())

    def cancel(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._task = None

    async def _wait(self) -> None:
        await asyncio.sleep(self.delay)
        # A request that is still running schedules its own release at the end;
        # keep polling as well so a lost request cannot pin GPU memory forever.
        while self._is_active():
            await asyncio.sleep(max(0.01, min(self.delay, 5.0)))
        try:
            await self._release()
            logger.info("Released idle local models after %.0f seconds", self.delay)
        except Exception:
            logger.exception("Could not release idle local models")
