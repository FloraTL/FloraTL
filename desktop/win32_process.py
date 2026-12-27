"""Windows events and job objects that tie the engine to the window.

A job ends every process in it when its last handle closes. The window holds
the only lasting handle, so the engine and the Ollama it started also end when
the window crashes.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes

WAIT_TIMEOUT = 0x102
SYNCHRONIZE = 0x00100000
EVENT_MODIFY_STATE = 0x0002
JOB_ASSIGN = 0x0001
JOB_KILL_ON_CLOSE = 0x2000
# A process stays in the job unless it is started with CREATE_BREAKAWAY_FROM_JOB.
JOB_BREAKAWAY_OK = 0x0800
JOB_EXTENDED_LIMITS = 9
ERROR_ALREADY_EXISTS = 183
INFINITE = 0xFFFFFFFF

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)


def _declare(name: str, result, *arguments) -> None:
    function = getattr(_kernel32, name)
    function.restype, function.argtypes = result, list(arguments)


_declare("CreateEventW", wintypes.HANDLE, wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR)
_declare("OpenEventW", wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR)
_declare("SetEvent", wintypes.BOOL, wintypes.HANDLE)
_declare("CreateMutexW", wintypes.HANDLE, wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
_declare("CloseHandle", wintypes.BOOL, wintypes.HANDLE)
_declare("WaitForMultipleObjects", wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE), wintypes.BOOL, wintypes.DWORD)
_declare("GetCurrentProcess", wintypes.HANDLE)
_declare("CreateJobObjectW", wintypes.HANDLE, wintypes.LPVOID, wintypes.LPCWSTR)
_declare("OpenJobObjectW", wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR)
_declare("AssignProcessToJobObject", wintypes.BOOL, wintypes.HANDLE, wintypes.HANDLE)
_declare("SetInformationJobObject", wintypes.BOOL, wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
_declare("TerminateJobObject", wintypes.BOOL, wintypes.HANDLE, wintypes.UINT)


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER), ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimits), ("IoInfo", ctypes.c_ulonglong * 6),
        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _checked(value):
    if not value:
        raise ctypes.WinError(ctypes.get_last_error())
    return value


class _Handle:
    def __init__(self, handle: int):
        self.handle: int | None = handle

    def close(self) -> None:
        if self.handle:
            _kernel32.CloseHandle(self.handle)
            self.handle = None


class Event(_Handle):
    @classmethod
    def create(cls, name: str | None = None) -> Event:
        return cls(_checked(_kernel32.CreateEventW(None, True, False, name)))

    @classmethod
    def open(cls, name: str) -> Event:
        return cls(_checked(_kernel32.OpenEventW(SYNCHRONIZE | EVENT_MODIFY_STATE, False, name)))

    def set(self) -> None:
        if self.handle:
            _kernel32.SetEvent(self.handle)


class Job(_Handle):
    @classmethod
    def create(cls, name: str | None = None) -> Job:
        job = cls(_checked(_kernel32.CreateJobObjectW(None, name)))
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = JOB_KILL_ON_CLOSE | JOB_BREAKAWAY_OK
        _checked(_kernel32.SetInformationJobObject(job.handle, JOB_EXTENDED_LIMITS, ctypes.byref(limits), ctypes.sizeof(limits)))
        return job

    @staticmethod
    def join(name: str) -> None:
        """Put this process, and whatever it starts, into the job.

        The engine does this itself. A virtual environment's python.exe only
        starts the real one, which would have escaped an assignment from outside.
        """
        job = Job(_checked(_kernel32.OpenJobObjectW(JOB_ASSIGN, False, name)))
        try:
            _checked(_kernel32.AssignProcessToJobObject(job.handle, _kernel32.GetCurrentProcess()))
        finally:
            job.close()

    def add(self, process_handle: int) -> None:
        _checked(_kernel32.AssignProcessToJobObject(self.handle, process_handle))

    def terminate(self) -> None:
        if self.handle:
            _kernel32.TerminateJobObject(self.handle, 1)


def wait_any(handles: list[int], seconds: float | None = None) -> int | None:
    """Index of the first handle that is signalled, or None after ``seconds``."""
    array = (wintypes.HANDLE * len(handles))(*handles)
    result = _kernel32.WaitForMultipleObjects(len(handles), array, False, INFINITE if seconds is None else int(seconds * 1000))
    if result == WAIT_TIMEOUT:
        return None
    if result >= len(handles):
        raise ctypes.WinError(ctypes.get_last_error())
    return result


def claim(name: str) -> bool:
    """Whether this process is the first with ``name``; it stays so until it ends."""
    handle = _checked(_kernel32.CreateMutexW(None, False, name))
    if ctypes.get_last_error() != ERROR_ALREADY_EXISTS:
        return True
    _kernel32.CloseHandle(handle)
    return False


def show_window_of(process_id: int) -> bool:
    """Bring the window of a process in front of the others.

    Windows does not let a program in the background take the focus, so the
    window is put on top for a moment; that works without it.
    """
    user32 = ctypes.WinDLL("user32")
    callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [callback, wintypes.LPARAM]
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, *[ctypes.c_int] * 4, wintypes.UINT]
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    for name in ("IsWindowVisible", "IsIconic", "GetWindowTextLengthW", "SetForegroundWindow"):
        getattr(user32, name).argtypes = [wintypes.HWND]
    found: list[int] = []

    @callback
    def look(window, _):
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(window, ctypes.byref(owner))
        if owner.value == process_id and user32.IsWindowVisible(window) and user32.GetWindowTextLengthW(window):
            found.append(window)
        return True

    user32.EnumWindows(look, 0)
    for window in found:
        if user32.IsIconic(window):
            user32.ShowWindow(window, 9)  # SW_RESTORE
        for place in (-1, -2):  # HWND_TOPMOST, HWND_NOTOPMOST
            user32.SetWindowPos(window, place, 0, 0, 0, 0, 0x0013)  # keep size and position, do not activate
        user32.SetForegroundWindow(window)
    return bool(found)
