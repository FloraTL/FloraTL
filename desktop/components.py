"""Downloads and installs the parts listed in components.json into the app's folder.

Every file has a fixed address, size and SHA-256. A download goes on where it
stopped, also after the app was closed, and a finished part is not repeated.
The engine is an ordinary Python in a folder of its own: wheels are ZIP files,
so no package manager is needed and the system Python and PATH stay untouched.
"""
from __future__ import annotations

import csv
import errno
import hashlib
import http.client
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections import deque
from collections.abc import Callable
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit
from urllib.request import url2pathname

from win32_graphics import AMD, list_adapters

logger = logging.getLogger("components")
CREATE_NO_WINDOW = 0x08000000
PARTS = ("engine", "models", "translator")
CHUNK = 1 << 20
WORKERS = 4
# How long a lost connection is awaited before the user has to press the button again.
PATIENCE = 600.0
# CUDA 12 on Windows. An older driver loads the libraries and then fails.
OLDEST_DRIVER = 528
# Where each kind of PC reads; the translation models are the same. "small" works without a GPU too.
MODES = {"large": "nvidia", "small": "cpu"}
# Until 0.7 a mode also chose the translation model.
OLDER_MODES = {"fast": "large", "medium": "small"}
# "for" of the translation model that every PC gets. One with "request" is downloaded only when the user asks for it.
USUAL = "usual"
# Reading and a small translation model together need this much GPU memory.
LARGE_MIB = 5600
# PaddlePaddle names CUDA 12 only for the RTX 30 series and later.
OLDEST_ARCHITECTURE = 8.0
# Files of earlier versions that no mode uses any more, and what took their place.
REPLACED = {"charspot_base.onnx": ("models/reading/charspot_base.onnx", "charspot_v2_base.onnx")}
# Translation models: those of this app, and those that the user brought.
WEIGHTS = ("weights", "own")
# Unpacked packages take more room than their downloads; both exist for a moment.
UNPACKED = {"wheel": 1.7, "python": 4.0, "ollama": 2.0}
SPARE_BYTES = 1 << 30


class SetupError(Exception):
    """``code`` names the message in locales, ``detail`` fills it."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code, self.detail = code, detail


class Paused(Exception):
    pass


@dataclass(frozen=True)
class Component:
    name: str
    version: str
    kind: str
    url: str
    size: int
    sha256: str
    part: str
    to: str = ""
    only: str = ""


def read_components(path: Path) -> list[Component]:
    listed = json.loads(path.read_text(encoding="utf-8"))
    return [Component(part=part, only=entry.pop("for", ""), **entry) for part in PARTS for entry in listed[part]]


@dataclass(frozen=True)
class Gpu:
    name: str
    driver: int
    mib: int = 8192
    architecture: float = OLDEST_ARCHITECTURE
    nvidia: bool = True


def find_amd_gpu() -> Gpu | None:
    """The largest AMD card. Ollama leaves out graphics inside the processor, whose names have none of these words."""
    try:
        cards = [item for item in list_adapters() if item.vendor == AMD and re.search(r"\bRX\b|\bPRO W|\bVII\b", item.name, re.I)]
    except (OSError, AttributeError):
        return None
    card = max(cards, key=lambda item: item.mib, default=None)
    return Gpu(card.name, 0, card.mib, nvidia=False) if card else None


def find_gpu() -> Gpu | None:
    # An old driver does not know the last value and then answers nothing at all.
    for architecture in (",compute_cap", ""):
        try:
            answer = subprocess.run(
                ["nvidia-smi", f"--query-gpu=name,driver_version,memory.total{architecture}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=15, creationflags=CREATE_NO_WINDOW, stdin=subprocess.DEVNULL)
            values = answer.stdout.strip().splitlines()[0].rsplit(",", 3 if architecture else 2)
            return Gpu(values[0].strip(), int(values[1].split(".")[0]), int(float(values[2])), *map(float, values[3:]))
        except (OSError, subprocess.SubprocessError, IndexError, ValueError):
            continue
    return find_amd_gpu()


def suitable_mode(gpu: Gpu | None) -> str:
    # PaddleOCR reads only on NVIDIA; Ollama translates on AMD too, through Vulkan.
    return "large" if gpu and gpu.nvidia and gpu.mib >= LARGE_MIB and gpu.architecture >= OLDEST_ARCHITECTURE else "small"


def mode_of(record: dict) -> str:
    """The mode of an installation; those before 0.5 have none."""
    chosen = record.get("mode", {}).get("id")
    chosen = OLDER_MODES.get(chosen, chosen)
    return chosen if chosen in MODES else "small" if record.get("engine", {}).get("for") == "cpu" else "large"


def digest(path: Path, stopped: threading.Event | None = None):
    value = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(CHUNK * 4):
            if stopped is not None and stopped.is_set():
                raise Paused
            value.update(block)
    return value


def fetch(component: Component, folder: Path, stopped: threading.Event, report: Callable[[int], None] = lambda received: None,
          waiting: Callable[[bool], None] = lambda lost: None, patience: float = PATIENCE, pause: float = 5) -> Path:
    """Download one file, continuing an earlier attempt, and return it only when its SHA-256 is right."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{component.sha256[:16]}.part"
    damaged = False
    while True:
        value = digest(path, stopped) if path.is_file() else hashlib.sha256()
        have = path.stat().st_size if path.is_file() else 0
        report(have)
        lost_at = None
        while have < component.size:
            before = have
            try:
                request = urllib.request.Request(component.url, headers={"User-Agent": "Floranslate", **({"Range": f"bytes={have}-"} if have else {})})
                with urllib.request.urlopen(request, timeout=30) as answer, path.open("ab") as output:
                    if have and answer.status != 206:  # The server starts from the beginning.
                        output.truncate(0)
                        have, value = 0, hashlib.sha256()
                    while block := answer.read(CHUNK):
                        if stopped.is_set():
                            raise Paused
                        output.write(block)
                        value.update(block)
                        have += len(block)
                        lost_at = None
                        waiting(False)
                        report(have)
                if have > component.size:
                    break
            except urllib.error.HTTPError as error:
                if error.code < 500 and error.code not in (408, 425, 429):
                    raise SetupError("gone", f"{component.name} ({error.code})") from error
            except OSError as error:
                if error.errno == errno.ENOSPC or getattr(error, "winerror", 0) == 112:
                    raise SetupError("disk_full") from error
                if component.url.startswith("file:"):
                    raise SetupError("lost", component.name) from error
                logger.warning("%s: %s", component.name, error)
            except http.client.HTTPException as error:
                logger.warning("%s: %r", component.name, error)
            if have >= component.size:
                break
            if have <= before:
                lost_at = lost_at or time.monotonic()
                waiting(True)
                if time.monotonic() - lost_at >= patience:
                    raise SetupError("offline")
            if stopped.wait(pause if have <= before else 0):
                raise Paused
        waiting(False)
        if have == component.size and value.hexdigest() == component.sha256:
            return path
        # Continuing a damaged file would fail for ever.
        path.unlink(missing_ok=True)
        if damaged:
            raise SetupError("damaged", component.name)
        damaged = True


def _inside(path: Path, root: Path) -> bool:
    # Compared as text: resolve() can answer differently while another thread creates the folder.
    return Path(os.path.abspath(path)).is_relative_to(os.path.abspath(root))


def _write(archive: zipfile.ZipFile, member: zipfile.ZipInfo, target: Path, root: Path) -> None:
    if not _inside(target, root):
        raise SetupError("damaged", member.filename)
    target.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(member) as source, target.open("wb") as output:
        shutil.copyfileobj(source, output, CHUNK)


def unpack_python(package: Path, engine: Path) -> None:
    with zipfile.ZipFile(package) as archive:
        for member in archive.infolist():
            if not member.is_dir() and member.filename.startswith("tools/"):
                _write(archive, member, engine / member.filename.removeprefix("tools/"), engine)


def unpack_wheel(wheel: Path, engine: Path) -> str:
    """Put a wheel into the engine's Python and return the name of its .dist-info folder."""
    packages = engine / "Lib" / "site-packages"
    information = ""
    with zipfile.ZipFile(wheel) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            first, *rest = PurePosixPath(member.filename).parts
            if first.endswith(".dist-info"):
                information = first
            target = packages / member.filename
            if first.endswith(".data"):
                scheme, *inside = rest
                if scheme in ("purelib", "platlib"):
                    target = packages.joinpath(*inside)
                elif scheme == "data" or inside[-1].lower().endswith(".dll"):
                    # Libraries of the Visual C++ runtime are found next to python.exe.
                    target = engine / inside[-1] if inside[-1].lower().endswith(".dll") else engine.joinpath(*inside)
                else:
                    continue  # Command line programs, which nothing here uses.
            _write(archive, member, target, engine)
    if not information:
        raise SetupError("damaged", wheel.name)
    return information


def _wheel_files(folder: Path, information: str) -> list[tuple[str, int | None]]:
    """The files of a wheel unpacked in this folder and their sizes, its own records last."""
    record = folder / information / "RECORD"
    if not re.fullmatch(r"[\w.+-]+\.dist-info", information) or not record.is_file():
        return []
    with record.open(encoding="utf-8", newline="") as file:
        rows = [(row[0], int(row[2]) if len(row) > 2 and row[2] else None) for row in csv.reader(file) if row]
    # Libraries found next to python.exe stay there.
    return sorted((row for row in rows if ".data/" not in row[0] and _inside(folder / row[0], folder)),
                  key=lambda row: (row[0].startswith(information), row[0].endswith("/RECORD")))


def remove_wheel(engine: Path, information: str) -> None:
    packages = engine / "Lib" / "site-packages"
    files = _wheel_files(packages, information)
    for name, _ in files:
        (packages / name).unlink(missing_ok=True)
    if files:
        shutil.rmtree(packages / information, ignore_errors=True)


def move_wheel(source: Path, target: Path, information: str) -> None:
    """Move the files of a wheel to another folder. A move that was cut off goes on when it is asked for again."""
    # RECORD moves last. After a move that was cut off and turned round it is in the target already.
    for name, _ in _wheel_files(source, information) or _wheel_files(target, information):
        if (source / name).is_file():
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            os.replace(source / name, target / name)


def is_whole(folder: Path, information: str) -> bool:
    files = _wheel_files(folder, information)
    return bool(files) and all((folder / name).is_file() and size in (None, (folder / name).stat().st_size) for name, size in files)


class ComponentInstaller:
    """Knows what is installed and installs the rest in its own thread.

    ``services`` holds Ollama; ``check`` runs the finished engine once and
    raises when it does not work; ``before`` and ``after`` surround changes to
    the engine's files, which must not be in use.
    """

    def __init__(self, root: Path, components: Path, services, check: Callable[[], None] = lambda: None,
                 before: Callable[[], None] = lambda: None, after: Callable[[bool], None] = lambda complete: None,
                 gpu: Callable[[], Gpu | None] = find_gpu):
        self.root, self._services = root, services
        self.engine_dir = root / "engine"
        # Packages that only another mode uses. Two modes have different files of the same names.
        self.parked_dir = root / "parked"
        self._downloads: Path = services.downloads_dir
        self._all = read_components(components)
        self._record_path = root / "installed.json"
        self._check, self._before, self._after, self._find_gpu = check, before, after, gpu
        self._gpu: Gpu | None = None
        self._gpu_known = threading.Event()
        self._lock = threading.Lock()
        self._versions_lock = threading.Lock()
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None
        self._received: dict[str, int] = {}
        self._lost: set[str] = set()
        self._speed: deque[tuple[float, int]] = deque()
        self.phase, self.error = "idle", {}
        try:
            self._record = json.loads(self._record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._record = {}
        # An interrupted installation goes on with the parts it was started for.
        begun = self._record.get("unfinished", {}).get("parts", "").split()
        self._chosen = tuple(part for part in PARTS if part in begun) or PARTS
        # The one translation model that the user asked for, instead of those that suit this PC.
        self._only = ""
        self._brings: list[Component] = []
        # A model that the user brought and that is not here yet, and what to remember about it.
        self._own: Component | None = None
        self._about: dict = {}

    # What there is
    @property
    def python(self) -> Path:
        return self.engine_dir / "python.exe"

    def look_for_gpu(self) -> None:
        self._gpu = self._find_gpu()
        self._gpu_known.set()

    def is_heavy(self, size: int) -> bool:
        """Whether a model is too large to stay on the graphics card beside the reading of letters."""
        return size >> 20 > (self._gpu.mib // 2 if self._gpu else 2048)

    @property
    def recommended(self) -> str:
        return suitable_mode(self._gpu) if self._gpu_known.is_set() else "large"

    @property
    def mode(self) -> str:
        # An installed engine keeps its mode: a graphics driver that is missing for a day changes nothing.
        return mode_of(self._record) if "mode" in self._record or "engine" in self._record else self.recommended

    def choose(self, mode: str) -> bool:
        """Remember how this PC is used. The parts for it still have to be installed."""
        if mode not in MODES or self.running:
            return False
        self._mark("mode", id=mode)
        return True

    def _suits(self, item: Component) -> bool:
        return item.only in ("", USUAL, MODES[self.mode])

    def _weights(self) -> list[Component]:
        return [item for item in self._all if item.kind == "weights"]

    def _removed(self) -> list[str]:
        """Models that the user deleted, which are not offered or installed again. Without any model all are."""
        there = any(self._services.has_weights(item.sha256) for item in self._weights())
        return self._record.get("removed", {}).get("models", "").split() if there else []

    def _components(self, *parts: str) -> list[Component]:
        removed = self._removed()
        return [item for item in self._all if item.part in (parts or PARTS) and self._suits(item) and item.name not in removed]

    def _asked(self, *parts: str) -> list[Component]:
        """What the installation that runs now is for."""
        if not self._only:
            return self._components(*parts)
        return [item for item in self._brings if item.part in parts]

    def _target(self, item: Component) -> Path:
        if item.kind == "file":
            return self.root / item.to
        if item.kind == "ollama":
            return self._services.ollama_exe
        if item.kind == "python":
            return self.python
        return self.engine_dir / "Lib" / "site-packages" / self._record.get(item.name, {}).get("info", "missing")

    def has(self, item: Component) -> bool:
        if item.kind == "weights":
            return self._services.has_translation_model(item.sha256)
        if item.kind == "own":
            return self._services.has_model(item.name)
        return self._record.get(item.name, {}).get("sha256") == item.sha256 and not self._parked(item) and self._target(item).exists()

    def _parked(self, item: Component) -> bool:
        """Whether another mode left this package here."""
        known = self._record.get(item.name, {})
        return "parked" in known and known["sha256"] == item.sha256

    def missing(self, *parts: str) -> list[Component]:
        """An OCR model of an earlier version counts as missing until its content was checked."""
        return [item for item in self._components(*parts) if not self.has(item)]

    @property
    def engine_ready(self) -> bool:
        """The engine was installed completely and passed its check."""
        engine = self._record.get("engine", {})
        applied = mode_of({"engine": engine, "mode": {"id": engine.get("mode")}})
        return applied == self.mode and engine.get("sha256") == self._engine_digest() and not self.missing("engine", "models")

    def _engine_digest(self) -> str:
        return hashlib.sha256("".join(sorted(item.sha256 for item in self._components("engine", "models"))).encode()).hexdigest()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _have(self, item: Component) -> int:
        if item.name in self._received:
            return self._received[item.name]
        if item.kind in WEIGHTS and self._services.has_weights(item.sha256):
            return item.size
        part = self._downloads / f"{item.sha256[:16]}.part"
        return item.size if self.has(item) or self._parked(item) else min(item.size, part.stat().st_size) if part.is_file() else 0

    def status(self) -> dict:
        parts = [{"id": part, "total": sum(item.size for item in items), "done": sum(self._have(item) for item in items)}
                 for part in PARTS for items in [self._asked(part) if self.running else self._components(part)]]
        chosen = [part for part in parts if part["id"] in self._chosen]
        left = sum(part["total"] - part["done"] for part in chosen)
        now, speed = time.monotonic(), 0.0
        while self._speed and now - self._speed[0][0] > 15:
            self._speed.popleft()
        if len(self._speed) > 1 and self._speed[-1][0] - self._speed[0][0] > 2:
            speed = max(0, self._speed[-1][1] - self._speed[0][1]) / (self._speed[-1][0] - self._speed[0][0])
        return {
            "phase": self.phase, "running": self.running, "model": self._name(self._only), "parts": parts, "chosen": list(self._chosen), "waiting": bool(self._lost),
            "unfinished": "unfinished" in self._record,
            "seconds": round(left / speed) if speed and self.phase == "downloading" else None, "error": self.error,
            "gpu": self._gpu.name if self._gpu else "", "gpuKnown": self._gpu_known.is_set(),
            "mode": self.mode, "recommended": self.recommended,
            "readsOnGpu": [name for name, device in MODES.items() if device == "nvidia"], "nvidia": bool(self._gpu and self._gpu.nvidia),
            "free": shutil.disk_usage(self.root).free, "need": self._room(self.missing(*self._chosen)),
        }

    def _mark(self, name: str, **values: str) -> None:
        """Remember a finished part, or forget it when no values are given."""
        with self._lock:
            self._record[name] = values
            if not values:
                del self._record[name]
            temporary = self._record_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(self._record, ensure_ascii=False, indent=0), encoding="utf-8")
            os.replace(temporary, self._record_path)

    # Installing
    def start(self, parts: tuple[str, ...] = PARTS, model: str = "") -> bool:
        """``model`` is the name of a single translation model to install, with Ollama when that is missing."""
        own = self._own if self._own and self._own.name == model else None
        only = own.name if own else next((item.name for item in self._weights() if self._name(item.name) == model), "")
        if self.running or model and not only:
            return False
        self._only = only
        if only:
            parts = ("translator",)
            if not own:
                self._keep_removed(only, False)
            # Without what is here already, so that the bar counts only what arrives.
            self._brings = [item for item in [*self._all, *([own] if own else [])]
                            if item.part == "translator" and (item.kind not in WEIGHTS or item.name == only) and not self.has(item)]
        self._chosen = tuple(part for part in PARTS if part in parts)
        self._stopped.clear()
        self.phase, self.error = "checking", {}
        self._thread = threading.Thread(target=self._run, name="install-components", daemon=True)
        self._thread.start()
        return True

    def start_own(self, item: Component, about: dict) -> bool:
        """Install a model that the user brought. A file that this app knows is installed under its own name."""
        if self.running:
            return False
        known = next((known for known in self._weights() if known.sha256 == item.sha256), None)
        if known:
            return self.start(model=self._name(known.name))
        self._own, self._about = item, about
        return self.start(model=item.name)

    def _check_own(self) -> None:
        """Only now is there time for the checksum of a file on this PC."""
        item = self._own
        if item and self._only == item.name and not item.sha256:
            path = Path(url2pathname(urlsplit(item.url).path))
            self._own = replace(item, sha256=digest(path, self._stopped).hexdigest())
            self._brings = [self._own if other is item else other for other in self._brings]

    def pause(self, seconds: float = 0) -> None:
        self._stopped.set()
        if seconds and self._thread is not None:
            self._thread.join(seconds)

    def _run(self) -> None:
        touches_engine = False
        try:
            if not self._gpu_known.is_set():
                self.look_for_gpu()
            if "mode" not in self._record:
                self._mark("mode", id=self.mode)
            if self._gpu and self._gpu.nvidia and self._gpu.driver < OLDEST_DRIVER and "engine" in self._chosen and MODES[self.mode] == "nvidia":
                raise SetupError("driver", str(self._gpu.driver))
            self._adopt()
            self._check_own()
            missing = [item for item in self._asked(*self._chosen) if not self.has(item)]
            self._require_room(missing)
            if not self._only:
                self._mark("unfinished", parts=" ".join(self._chosen))
            touches_engine = "engine" in self._chosen and not self.engine_ready
            if touches_engine:
                self._before()
                self._mark("engine")
                self._exchange()
                missing = self.missing(*self._chosen)
            self.phase = "downloading"
            self._speed.clear()
            weights = self._get_all([item for item in missing if item.kind not in WEIGHTS or not self._services.has_weights(item.sha256)])
            self.phase = "finishing"
            for item in missing:
                if item.kind == "weights":
                    self._services.add_translation_model(weights.get(item.sha256), item.sha256)
                elif item.kind == "own":
                    self._services.add_own_model(weights.get(item.sha256), item.sha256, item.name, self._about)
                    self._own = None
            if touches_engine:
                self._check()
                self._mark("engine", sha256=self._engine_digest(), mode=self.mode, **{"for": MODES[self.mode]})
            self._remove_replaced()
            if not self._only:
                self._mark("unfinished")
            self.phase = "done"
        except Paused:
            self.phase = "paused"
        except SetupError as error:
            logger.warning("Setup stopped: %s", error)
            self.phase, self.error = "failed", {"code": error.code, "detail": error.detail}
        except Exception as error:
            logger.exception("Setup failed")
            full = getattr(error, "errno", 0) == errno.ENOSPC or getattr(error, "winerror", 0) == 112
            self.phase, self.error = "failed", {"code": "disk_full" if full else "other", "detail": str(error) or type(error).__name__}
        finally:
            self._received.clear()
            self._lost.clear()
            try:
                self._services.stop()
            finally:
                if touches_engine:
                    self._after(self.phase == "done")

    def _exchange(self) -> None:
        """Put the packages of other modes aside and bring back those of this one.

        Everything goes aside before anything comes back, because both can have
        files of the same names.
        """
        packages = self.engine_dir / "Lib" / "site-packages"
        wanted = {item.name: item.sha256 for item in self._components("engine")}
        known = {item.name: item.sha256 for item in self._all}
        wheels = {name: values for name, values in self._record.items() if "info" in values}
        for name, values in wheels.items():
            current, state = known.get(name) == values["sha256"], values.get("parked")
            if state and not current:
                if state == "moving":
                    move_wheel(packages, self.parked_dir / name, values["info"])
                self._forget_parked(name)
            elif name not in wanted and not current:
                # This version of the app no longer uses it.
                remove_wheel(self.engine_dir, values["info"])
                self._mark(name)
            elif name not in wanted and state != "yes":
                self._mark(name, **{**values, "parked": "moving"})
                move_wheel(packages, self.parked_dir / name, values["info"])
                self._mark(name, **{**values, "parked": "yes"})
        back = [name for name in wheels if name in wanted and "parked" in self._record.get(name, {})]
        for name in back:
            values = self._record[name]
            self._mark(name, **{**values, "parked": "moving"})
            move_wheel(self.parked_dir / name, packages, values["info"])
        # Some of them share a file, so they are complete only together.
        for name in back:
            values = {key: value for key, value in self._record[name].items() if key != "parked"}
            if is_whole(packages, values["info"]):
                self._mark(name, **values)
                shutil.rmtree(self.parked_dir / name, ignore_errors=True)
            else:
                remove_wheel(self.engine_dir, values["info"])
                self._forget_parked(name)

    def _forget_parked(self, name: str) -> None:
        self._mark(name)
        shutil.rmtree(self.parked_dir / name, ignore_errors=True)

    # Single translation models
    def _name(self, file: str) -> str:
        """The name that Ollama and the settings know a file by."""
        # Not at the top: the engine's process reads this file before it can find the server's.
        from app.core.local_model import LOCAL_MODELS
        item = next((item for item in self._weights() if item.name == file), None)
        return LOCAL_MODELS[item.sha256].name if item and item.sha256 in LOCAL_MODELS else file

    def models(self) -> list[dict]:
        ollama = sum(item.size - self._have(item) for item in self._all if item.kind == "ollama")
        known = [{"name": self._name(item.name), "installed": self.has(item), "bytes": item.size if self._services.has_weights(item.sha256) else 0,
                  "left": item.size - self._have(item) + ollama, "usual": item.only == USUAL} for item in self._weights()]
        own = [{"name": name, "installed": True, "left": 0, "usual": False, "own": True, **about} for name, about in self._services.own_models().items()]
        coming = self._own
        if coming:
            own.append({"name": coming.name, "installed": False, "usual": False, "own": True, **self._about, "bytes": 0, "left": coming.size - self._have(coming) + ollama})
        return [*known, *own]

    def forget_own(self) -> None:
        """The user no longer wants the model that is not here yet."""
        if not self.running:
            self._own, self._only, self.phase = None, "", "idle"

    def _keep_removed(self, file: str, removed: bool) -> None:
        names = [name for name in self._record.get("removed", {}).get("models", "").split() if name != file]
        self._mark("removed", models=" ".join([*names, file] if removed else names))

    def remove_model(self, name: str) -> None:
        if self.running:
            raise SetupError("other", "installing")
        if name in self._services.own_models():
            return self._services.remove_own_model(name)
        item = next(item for item in self._weights() if self._name(item.name) == name)
        self._services.remove_translation_model(item.sha256)
        self._keep_removed(item.name, True)

    # What only other modes use
    def _unused(self, *parts: str) -> list[Component]:
        used = {item.name for item in self._components(*parts)}
        return [item for item in self._all if item.part in parts and item.name not in used]

    def unused_bytes(self) -> dict[str, int]:
        """What is kept so that going back to another mode needs no download, by the folder it is in."""
        return {
            "parked": sum(path.stat().st_size for path in self.parked_dir.rglob("*") if path.is_file()),
            "models": sum(item.size for item in self._unused("models") if self.has(item)),
        }

    def remove_unused(self) -> None:
        if self.running:
            raise SetupError("other", "installing")
        for item in self._unused("models"):
            if item.name in self._record:
                self._mark(item.name)
                self._target(item).unlink(missing_ok=True)
        for name in [name for name, values in self._record.items() if values.get("parked") == "yes"]:
            self._forget_parked(name)

    def _remove_replaced(self) -> None:
        """Only files that this app downloaded, and only once the new one is there."""
        for name, (path, successor) in REPLACED.items():
            if name in self._record and any(item.name == successor and self.has(item) for item in self._all):
                try:
                    (self.root / path).unlink(missing_ok=True)
                except OSError:
                    logger.warning("Could not remove %s", name)
                else:
                    self._mark(name)

    def _adopt(self) -> None:
        """Take over files of earlier versions after checking them; a damaged one is downloaded again."""
        for item in self._components("models"):
            path = self._target(item)
            if item.name not in self._record and path.is_file():
                if path.stat().st_size == item.size and digest(path, self._stopped).hexdigest() == item.sha256:
                    self._mark(item.name, sha256=item.sha256)
                else:
                    path.unlink()

    def _room(self, missing: list[Component]) -> int:
        """Free space needed: all unpacked files, and the archives that are open at the same time."""
        missing = [item for item in missing if not self._parked(item)]
        if not missing:
            return 0
        whole = sum(item.size - self._have(item) for item in missing if item.kind not in UNPACKED)
        unpacked = sum(int(item.size * UNPACKED[item.kind]) for item in missing if item.kind in UNPACKED)
        archives = sorted((item.size for item in missing if item.kind in UNPACKED), reverse=True)[:WORKERS]
        return whole + unpacked + sum(archives) + SPARE_BYTES

    def _require_room(self, missing: list[Component]) -> None:
        need = self._room(missing)
        free = shutil.disk_usage(self.root).free
        if free < need:
            raise SetupError("disk", f"{(need - free) / (1 << 30):.1f}GB")

    def _get_all(self, missing: list[Component]) -> dict[str, Path]:
        """Returns the downloaded weights by their SHA-256; everything else is in its place already."""
        weights: dict[str, Path] = {}
        # Two files with the same content would be written to one place at the same time.
        turns = {item.sha256: threading.Lock() for item in missing}

        def get(item: Component) -> None:
            with turns[item.sha256]:
                get_alone(item)

        def get_alone(item: Component) -> None:
            def report(received: int) -> None:
                self._received[item.name] = received
                self._speed.append((time.monotonic(), sum(self._received.values())))

            def waiting(lost: bool) -> None:
                (self._lost.add if lost else self._lost.discard)(item.name)

            path = fetch(item, self._downloads, self._stopped, report, waiting)
            if self._stopped.is_set():
                raise Paused
            if item.kind in WEIGHTS:
                weights[item.sha256] = path
            else:
                self._put(item, path)

        # Known before the first report, so that the speed counts only what arrives now.
        self._received.update({item.name: self._have(item) for item in missing})
        with ThreadPoolExecutor(WORKERS, thread_name_prefix="download") as pool:
            running = [pool.submit(get, item) for item in missing]
            wait(running, return_when=FIRST_EXCEPTION)
            failed = [task.exception() for task in running if task.done() and task.exception()]
            if failed:
                paused = self._stopped.is_set()
                self._stopped.set()  # The others keep what they have and go on next time.
                pool.shutdown(cancel_futures=True)
                raise Paused if paused else failed[0]
        return weights

    def _put(self, item: Component, path: Path) -> None:
        information = ""
        if item.kind == "file":
            target = self._target(item)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, target)
            # The engine would take the new files for outdated ones and fetch them again.
            # Windows refuses to delete a file that another thread is deleting.
            with self._versions_lock:
                (self.root / "models" / "wit-model-versions.json").unlink(missing_ok=True)
        elif item.kind == "python":
            unpack_python(path, self.engine_dir)
        elif item.kind == "wheel":
            remove_wheel(self.engine_dir, self._record.get(item.name, {}).get("info", ""))
            information = unpack_wheel(path, self.engine_dir)
        elif item.kind == "ollama":
            self._services.unpack_ollama(path)
        self._mark(item.name, sha256=item.sha256, **({"info": information} if information else {}))
        path.unlink(missing_ok=True)
