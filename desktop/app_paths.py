"""Where the desktop app keeps its files, and the settings the engine reads from its environment."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from components import MODES, mode_of

# The folder keeps the first name of the program: it holds the models, the settings and the extension Chrome has loaded.
APP_NAME = "WebImageTranslator"
APP_VERSION = "1.0.0"
# Chrome is told 8765. Another port is for checking a build beside the installed app.
SERVER_PORT = int(os.environ.get("WIT_DESKTOP_PORT") or 8765)
# Not Ollama's usual port, so an Ollama the user installed themselves never answers for ours.
OLLAMA_URL = os.environ.get("WIT_OLLAMA_URL") or "http://127.0.0.1:11436"


def frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def uses_installed_engine() -> bool:
    """The program brings no engine of its own. From source, the development environment is the engine."""
    return frozen() or os.environ.get("WIT_DESKTOP_SETUP") == "1"


def bundle_dir() -> Path:
    if frozen():
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parents[1]


def source_dir() -> Path:
    """The Python files that the installed engine runs: ``desktop`` and ``server``."""
    return bundle_dir() / "source" if frozen() else bundle_dir()


def components_file() -> Path:
    return source_dir() / "desktop" / "components.json"


def ui_dir() -> Path:
    return bundle_dir() / "ui" if frozen() else Path(__file__).resolve().parent / "ui"


def local_dir() -> Path:
    configured = os.environ.get("WIT_DESKTOP_HOME")
    base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    root = Path(configured) if configured else base / APP_NAME
    root.mkdir(parents=True, exist_ok=True)
    return root


def data_dir(root: Path) -> Path:
    return root / "data"


def models_dir(root: Path) -> Path:
    return root / "models"


def extension_dir(root: Path) -> Path:
    return root / "extension"


def share_code(root: Path, code: str) -> None:
    """Give the extension its connection code, so that nobody has to paste it.

    Chrome lets only the extension itself read a file of its folder. Asking the
    engine for the code would be weaker: another extension can send any
    ``Origin`` it likes.
    """
    path = extension_dir(root) / "connection.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"code": code}), encoding="utf-8")
    temporary.replace(path)


def logs_dir(root: Path) -> Path:
    return root / "logs"


def pc_mode(root: Path) -> str:
    """How this PC reads and translates; the installer keeps it in its record."""
    try:
        return mode_of(json.loads((root / "installed.json").read_text(encoding="utf-8")))
    except (OSError, ValueError, AttributeError):
        return "large"


def engine_environment(root: Path) -> dict[str, str]:
    """Must be set before the server or PaddleOCR is imported."""
    models = models_dir(root)
    environment = {
        "WIT_DATA_DIR": str(data_dir(root)),
        "WIT_OCR_MODEL_DIR": str(models),
        "PADDLE_PDX_CACHE_HOME": str(models),
        "WIT_OLLAMA_URL": OLLAMA_URL,
    }
    if uses_installed_engine():
        environment |= {"WIT_INPAINT_MODEL_PATH": str(models / "inpainting" / "lama_fp32.onnx"), "WIT_READING_MODEL_DIR": str(models / "reading")}
        from app.core.local_model import SMALL_MODEL
        device, model = MODES[pc_mode(root)]
        if device == "cpu":
            environment["WIT_OCR_DEVICE"] = "cpu"
        if model == "1.8b":
            environment["WIT_OLLAMA_MODEL"] = SMALL_MODEL.name
    return environment


def prepare_files(root: Path) -> None:
    """Put the bundled extension and the small files of the models where Chrome and the engine look for them."""
    for folder in (data_dir(root), models_dir(root), logs_dir(root)):
        folder.mkdir(parents=True, exist_ok=True)
    extension = bundle_dir() / "extension" if frozen() else bundle_dir() / "extension" / "dist"
    if extension.exists():
        # Refresh the managed unpacked extension on every launch. Hotfixes can
        # legitimately keep the same manifest version, and a version-only
        # comparison otherwise leaves Chrome pointing at stale JavaScript.
        managed = extension_dir(root)
        shutil.copytree(extension, managed, dirs_exist_ok=True)
        # Every build names its shared code anew.
        for old in managed.glob("shared-*.js"):
            if not (extension / old.name).exists():
                old.unlink(missing_ok=True)
    if uses_installed_engine():
        # Character list, kanji readings and licences. The models themselves are downloaded.
        shutil.copytree(source_dir() / "models", models_dir(root), dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.onnx", "*.part"))
