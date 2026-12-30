"""Everything the window's page can ask for. No other code talks to the page.

Every public method of ``AppApi`` can be called from ``ui/app.js`` and answers
with plain values. Messages are codes; their text is in ``locales``. The
pairing token never goes to the page.
"""
from __future__ import annotations

import base64
import ctypes
import json
import logging
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from collections.abc import Callable
from pathlib import Path
from urllib.parse import quote

import own_models

from app.core import interface
from app_paths import APP_VERSION, SERVER_PORT, bundle_dir, data_dir, extension_dir, frozen, language_file, logs_dir, models_dir, prepare_files
from app_window import choose_file
from components import PARTS, ComponentInstaller
from engine_supervisor import EngineSupervisor
from local_services import LocalServiceInstaller
from own_models import Found, OwnModelError
from win32_clipboard import copy_text
from windows_fonts import fonts_for

PAGES = {
    "chatgpt_usage": "https://chatgpt.com/settings/usage",
    "antigravity_setup": "https://antigravity.google/docs/install",
}
LARGEST_FONT = 30_000_000
logger = logging.getLogger("window")


class EngineRefused(OSError):
    """The engine answered why it did not do something."""


class EngineClient:
    def __init__(self, root: Path, port: int):
        self._token_path = data_dir(root) / "pairing-token"
        self._address = f"http://127.0.0.1:{port}"

    def token(self) -> str:
        return self._token_path.read_text(encoding="utf-8").strip()

    def ask(self, path: str, body: dict | None = None, method: str = "", timeout: float = 5):
        return json.loads(self.read(path, body, method, timeout))

    def read(self, path: str, body: dict | None = None, method: str = "", timeout: float = 5) -> bytes:
        request = urllib.request.Request(
            self._address + path, data=json.dumps(body).encode() if body is not None else None,
            method=method or ("GET" if body is None else "POST"),
            headers={"Content-Type": "application/json", "X-Pairing-Token": self.token(), "X-Desktop-App": APP_VERSION},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            raise EngineRefused(refusal(error)) from error


def refusal(error: urllib.error.HTTPError) -> str:
    """The engine's own words, or the bare status."""
    try:
        answer = json.loads(error.read())
        return str((answer.get("error") or answer["detail"])["message"])
    except (ValueError, KeyError, TypeError, AttributeError):
        return str(error)


def open_folder(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    os.startfile(folder)  # type: ignore[attr-defined]


def chrome_path() -> Path | None:
    folders = [os.environ.get(name) for name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]
    candidates = [Path(folder) / "Google/Chrome/Application/chrome.exe" for folder in folders if folder]
    return next((path for path in candidates if path.is_file()), None)


def folder_bytes(*folders: Path) -> int:
    total = 0
    pending = [str(folder) for folder in folders]
    while pending:
        try:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(entry.path)
                    else:
                        total += entry.stat(follow_symlinks=False).st_size
        except OSError:
            continue
    return total


class AppApi:
    def __init__(self, root: Path, engine: EngineSupervisor, installer: LocalServiceInstaller, setup: ComponentInstaller,
                 port: int = SERVER_PORT, own_engine: bool = False):
        # pywebview offers every attribute without a leading underscore to the page.
        interface.keep_in(language_file(root))
        self._root = root
        self._engine = engine
        self._installer = installer
        self._setup = setup
        # From source the engine is the development environment, which needs no installation.
        self._ready = own_engine
        self._own_engine = own_engine
        self._client = EngineClient(root, port)
        self._preparing = True
        self._last: dict = {}
        self._seen_path = data_dir(root) / "extension-seen.json"
        self._seen = self._read_seen()
        self._switching = threading.Lock()
        self._task = {"name": "", "text": "", "error": ""}
        self._font = b""
        self._found: Found | None = None

    # Started and stopped by the window.
    def _start(self) -> None:
        try:
            prepare_files(self._root)
        except OSError:
            # Another copy may be using a file; the older files still work.
            logger.exception("Could not refresh the bundled files")
        self._setup_ended()
        self._preparing = False
        if not self._own_engine:
            self._setup.look_for_gpu()

    def _setup_ended(self, complete: bool = True) -> None:
        self._ready = self._own_engine or self._setup.engine_ready
        if self._ready:
            self._engine.start()

    def _stop(self) -> None:
        self._setup.pause()
        self._installer.stop()
        self._engine.stop()

    def _read_seen(self) -> float:
        try:
            return float(json.loads(self._seen_path.read_text(encoding="utf-8"))["seenAt"])
        except (OSError, ValueError, KeyError, TypeError):
            return 0.0

    def _remember_seen(self, seen: float) -> None:
        # Once a minute is enough to tell the user when Chrome was here last.
        if seen and seen - self._seen < 60:
            return
        self._seen = seen
        try:
            self._seen_path.write_text(json.dumps({"seenAt": seen}), encoding="utf-8")
        except OSError:
            logger.exception("Could not store when Chrome was seen")

    def _call(self, action: Callable[[], object], code: str) -> dict:
        try:
            result = action()
            return {"ok": True, **(result if isinstance(result, dict) else {})}
        except Exception as error:
            logger.warning("%s: %s", code, error)
            return {"ok": False, "code": code, "detail": str(error)}

    # Language of the texts
    def texts(self) -> dict:
        """All texts of the page, in the user's language, and what they can choose from."""
        known, code = interface.locales(), interface.language()
        return {
            **interface.section("app"), "language": {**known[code]["language"], "code": code}, "interfaceLanguages": interface.names(),
            # The balloons of the font screen speak the language of the translations.
            "samples": {other: {name: texts["app"]["fonts"][name] for name in ("sample", "sampleSmall", "sampleSound")} for other, texts in known.items()},
        }

    def choose_language(self, code: str) -> dict:
        """The engine reads the same file, and Chrome asks the engine once a minute."""
        return self._call(lambda: interface.choose(code), "save_failed")

    def let_translations_follow(self, choice: str) -> dict:
        """What to do with the language of the translations when that of the interface changes."""
        return self._call(lambda: interface.let_translations_follow(choice), "save_failed")

    # Home
    def state(self) -> dict:
        """Asked every second. A busy engine keeps the last answer."""
        engine = "starting" if self._preparing else self._engine.state if self._ready else "setup"
        answered = False
        if engine == "ready":
            try:
                self._last = self._client.ask("/v1/desktop/state", timeout=2)
                answered = True
            except (OSError, ValueError):
                pass
        models = self._setup.models()
        local = self._installer.ollama_exe.is_file() and any(model["installed"] for model in models)
        seen, refused = self._last.get("extensionSeenAt", 0), self._last.get("extensionRefusedAt", 0)
        if answered and seen:
            self._remember_seen(seen)
        return {
            "version": APP_VERSION, "engine": engine, "known": bool(self._last),
            "on": self._last.get("translationEnabled", True), "jobs": self._last.get("activeJobs", 0) if answered else 0,
            "held": self._last.get("modelsHeld", False),
            "autoUpdate": self._last.get("autoUpdateEnabled", False),
            "idleRelease": self._last.get("idleReleaseEnabled", True),
            "idleSeconds": self._last.get("idleReleaseSeconds", 300),
            "reading": self._last.get("reading"), "readingImported": self._last.get("readingImported", True), "logins": self._last.get("logins"), "languages": self._last.get("languages"),
            "translationsFollow": interface.translations_follow(),
            "wantedScreen": self._last.get("wantedScreen"), "start": self._last.get("start"),
            "chrome": "refused" if refused > seen else "seen" if self._seen else "unknown",
            "chromeSeenAt": self._seen, "localModels": models, "localAi": local, "localUpdate": local and not self._own_engine and bool(self._setup.missing("translator")),
            "task": dict(self._task), "setup": {**self._setup.status(), "own": self._own_engine},
        }

    def works(self) -> list | None:
        """None while the engine cannot answer, for example between two engines."""
        return self._ask_or_none("/v1/desktop/works")

    # Works and names
    def all_works(self) -> list | None:
        return self._ask_or_none("/v1/desktop/works?limit=5000")

    def work_names(self, work: str, language: str = "ko") -> dict | None:
        return self._ask_or_none(f"/v1/glossary/works/{quote(work, safe='')}/names?language={quote(language, safe='')}")

    def _ask_or_none(self, path: str):
        try:
            return self._client.ask(path)
        except (OSError, ValueError):
            return None

    def _manage(self, path: str, body: dict | None = None, method: str = "POST", timeout: float = 10) -> dict:
        # Without a text of its own for "refused", the page shows the engine's words.
        return self._call(lambda: self._client.ask(f"/v1/glossary/{path}", body, method, timeout), "refused")

    def change_work(self, work: str, values: dict) -> dict:
        return self._manage(f"works/{quote(work, safe='')}/change", values)

    def merge_works(self, work: str, into: str, spellings: dict, language: str = "ko") -> dict:
        return self._manage(f"works/{quote(work, safe='')}/merge", {"into": into, "spellings": spellings, "language": language})

    def tell_apart(self, work: str) -> dict:
        return self._manage(f"works/{quote(work, safe='')}/different")

    def delete_work(self, work: str) -> dict:
        return self._manage(f"works/{quote(work, safe='')}", method="DELETE")

    def delete_all_works(self) -> dict:
        return self._manage("works", method="DELETE")

    def undo_names(self) -> dict:
        return self._manage("undo")

    def suggest_names(self, work: str, sources: list[str]) -> dict:
        # The model may have to be loaded first.
        return self._manage(f"works/{quote(work, safe='')}/suggest", {"sources": sources, "load_model": True}, timeout=180)

    def export_names(self, work: str = "") -> dict:
        def write():
            data = self._client.ask("/v1/glossary/export" + (f"?work_id={quote(work, safe='')}" if work else ""), timeout=30)
            path = choose_file(interface.section("app")["names"]["fileName"])
            if path:
                path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            return {"path": str(path or "")}
        return self._call(write, "file_failed")

    def import_names(self) -> dict:
        def read():
            path = choose_file()
            if not path:
                return {"work": ""}
            if path.stat().st_size > 2_000_000:
                raise ValueError("too large")
            return {"work": self._client.ask("/v1/glossary/import", json.loads(path.read_text(encoding="utf-8-sig")), timeout=30)["imported"][0]}
        return self._call(read, "file_failed")

    # Fonts
    def fonts(self) -> list | None:
        return self._ask_or_none("/v1/desktop/fonts")

    def font_data(self, key: str) -> dict:
        return self._call(lambda: {"data": base64.b64encode(self._client.read(f"/v1/fonts/{quote(key, safe='')}", timeout=30)).decode()}, "font_failed")

    def get_font(self, name: str) -> dict:
        return self._call(lambda: self._client.ask(f"/v1/desktop/fonts/get/{quote(name, safe='')}", {}, timeout=300), "refused")

    def choose_font(self) -> dict:
        """The file for the page to try. ``add_font`` keeps it when that worked."""
        def read():
            path = choose_file(kinds="TTF OTF (*.ttf;*.otf)")
            self._font = b""
            if path and path.stat().st_size <= LARGEST_FONT:
                self._font = path.read_bytes()
            return {"data": base64.b64encode(self._font).decode(), "tooLarge": bool(path and not self._font)}
        return self._call(read, "font_failed")

    def add_font(self) -> dict:
        return self._call(lambda: self._client.ask("/v1/desktop/fonts", {"data": base64.b64encode(self._font).decode()}, timeout=60), "refused")

    def windows_fonts(self) -> list[str]:
        """Those that can write the translations."""
        return fonts_for((self._last.get("reading") or {}).get("targetLanguage", "ko"))

    def add_windows_font(self, name: str) -> dict:
        return self._call(lambda: self._client.ask("/v1/desktop/fonts", {"installed": name}), "refused")

    def remove_font(self, name: str) -> dict:
        return self._call(lambda: self._client.ask(f"/v1/desktop/fonts/{quote(name, safe='')}", method="DELETE"), "refused")

    # Translation on or off
    def switch(self, enabled: bool) -> dict:
        def work():
            with self._switching:
                # Stopping a page and freeing the models can take a while.
                answer = self._client.ask("/v1/settings/translation", {"enabled": bool(enabled)}, timeout=90)
                self._last["translationEnabled"] = answer["enabled"]
        return self._call(work, "switch_failed")

    def start(self) -> dict:
        """Translate the page that Chrome shows. ``state`` tells what became of it."""
        def work():
            # Windows lets Chrome come to the front only when the program in front allows it.
            ctypes.windll.user32.AllowSetForegroundWindow(-1)
            self._last["start"] = {**self._client.ask("/v1/desktop/start", {}), "phase": "asked", "site": "", "message": ""}
        return self._call(work, "refused")

    def free_models(self, seconds: float = 40) -> dict:
        """Free the models now and wait until their memory is back; translation stays on."""
        def work():
            # An engine that has just unloaded the models may still have to end the program that held them.
            self._client.ask("/v1/desktop/free-models", {}, timeout=60)
            until = time.monotonic() + seconds
            while time.monotonic() < until:
                try:
                    now = self._client.ask("/v1/desktop/state", timeout=2)
                except (OSError, ValueError):
                    now = {"modelsHeld": True, "activeJobs": 0}  # The engine is starting again.
                if not now["modelsHeld"]:
                    self._last = now
                    return
                if now["activeJobs"]:
                    raise RuntimeError("A page has begun meanwhile")
                time.sleep(0.2)
            raise TimeoutError("The models are still in memory")
        return self._call(work, "free_failed")

    def restart_engine(self) -> dict:
        return self._call(self._engine.restart, "restart_failed")

    # First installation
    def install_all(self, parts: list[str] | None = None) -> dict:
        """Download and install what is missing, or go on after a pause; ``state`` reports the progress."""
        if self._task["name"] or not self._setup.start(tuple(parts or PARTS)):
            return {"ok": False, "code": "install_busy"}
        return {"ok": True}

    def change_pc(self, mode: str) -> dict:
        """Read and translate in the way that suits this PC, and install what that needs."""
        if self._task["name"] or not self._setup.choose(mode):
            return {"ok": False, "code": "install_busy"}
        if not self._ready:
            return {"ok": True}  # The page of the installation has a button of its own.
        return self.install_all(list(PARTS if self._installer.ollama_exe.is_file() else PARTS[:2]))

    def pause_install(self) -> dict:
        self._setup.pause()
        return {"ok": True}

    # Chrome
    def open_chrome(self) -> dict:
        def work():
            chrome = chrome_path()
            copy_text(str(extension_dir(self._root)))
            if chrome is None:
                raise FileNotFoundError("chrome.exe")
            subprocess.Popen([str(chrome), "chrome://extensions/"])
        return self._call(work, "chrome_missing")

    def open_extension(self) -> dict:
        return self._call(lambda: open_folder(extension_dir(self._root)), "folder_failed")

    def copy_extension_path(self) -> dict:
        return self._call(lambda: copy_text(str(extension_dir(self._root))), "copy_failed")

    def new_code(self) -> dict:
        def work():
            self._client.ask("/v1/desktop/token", {})
            self._last.update(extensionSeenAt=0, extensionRefusedAt=0)
            self._remember_seen(0.0)
        return self._call(work, "code_failed")

    # Storage
    def storage(self) -> list[dict]:
        services = self._installer
        ollama, libre = services.ollama_exe.is_file(), services.libre_exe.is_file()
        program = folder_bytes(bundle_dir()) if frozen() else 0
        unused = self._setup.unused_bytes()
        translator, models = folder_bytes(services.ollama_dir), self._setup.models()
        cache = [data_dir(self._root) / f"cache.sqlite3{end}" for end in ("", "-wal", "-shm")]
        return [
            {"id": "engine", "bytes": program + folder_bytes(self._setup.engine_dir), "version": APP_VERSION, "installed": True},
            {"id": "models", "bytes": folder_bytes(models_dir(self._root)) - unused["models"], "installed": True},
            {"id": "fonts", "bytes": folder_bytes(data_dir(self._root) / "fonts"), "installed": True},
            {"id": "ollama", "bytes": translator - sum(model["bytes"] for model in models), "whole": translator, "version": services.ollama_version(),
             "installed": ollama, "can": "remove" if ollama else "install", "models": services.installed_models()},
            *({"id": model["name"], "model": True, **model, "can": "remove" if model["installed"] else "install"} for model in models),
            {"id": "libretranslate", "bytes": folder_bytes(services.libre_dir, services.uv_dir), "installed": libre,
             "version": services.libretranslate_version(), "can": "remove" if libre else "install"},
            {"id": "unused", "bytes": sum(unused.values()), "installed": True, "can": "remove"},
            {"id": "downloads", "bytes": folder_bytes(services.downloads_dir), "installed": True, "can": "remove"},
            {"id": "translations", "bytes": sum(path.stat().st_size for path in cache if path.is_file()), "installed": True, "can": "remove"},
        ]

    def install(self, name: str) -> dict:
        """Start an installation; ``state`` reports its progress."""
        if name == "ollama":
            return self.install_all(["translator"])
        if self._is_model(name):
            started = not self._task["name"] and self._setup.start(model=name)
            return {"ok": True} if started else {"ok": False, "code": "install_busy"}
        work = {"libretranslate": self._installer.install_libretranslate}.get(name)
        if work is None or self._installer.installing or self._task["name"] or self._setup.running:
            return {"ok": False, "code": "install_busy"}
        self._task = {"name": name, "text": "", "error": ""}

        def run() -> None:
            error = ""
            try:
                work(lambda text: self._task.update(text=text))
            except Exception as problem:
                logger.exception("Could not install %s", name)
                error = str(problem) or type(problem).__name__
            finally:
                # The engine starts the service again when a translation needs it.
                self._installer.stop()
                self._task = {"name": "", "text": "", "error": error, "last": name}

        threading.Thread(target=run, name=f"install-{name}", daemon=True).start()
        return {"ok": True}

    # Models of the user's own choice. The page gets no address that it could change.
    def _offer(self, found: Found | None) -> dict:
        self._found = found
        if found is None:
            return {"found": None}
        return {"found": {
            "title": found.title, "licence": found.licence, "online": bool(found.page), "chosen": found.chosen,
            "files": [{"name": item["name"], "size": item["size"], "heavy": self._setup.is_heavy(item["size"])} for item in found.files]}}

    def _own(self, action: Callable[[], dict | None]) -> dict:
        try:
            return {"ok": True, **(action() or {})}
        except OwnModelError as error:
            return {"ok": False, "code": error.code, "detail": ""}
        except Exception as error:
            logger.exception("Own model")
            return {"ok": False, "code": "model_failed", "detail": str(error)}

    def find_model(self, address: str) -> dict:
        """What a repository on Hugging Face offers."""
        return self._own(lambda: self._offer(own_models.find(address)))

    def choose_model_file(self) -> dict:
        def work():
            path = choose_file(kinds="GGUF (*.gguf)")
            return self._offer(own_models.from_file(path) if path else None)
        return self._own(work)

    def get_found_model(self, file: str) -> dict:
        """Install the file that the user chose from what was found; ``state`` reports the progress."""
        def work():
            if self._found is None or self._task["name"] or self._setup.running:
                raise OwnModelError("install_busy")
            if not self._setup.start_own(*own_models.component(self._found, file)):
                raise OwnModelError("install_busy")
            self._found = None
        return self._own(work)

    def forget_model(self) -> dict:
        self._found = None
        self._setup.forget_own()
        return {"ok": True}

    def open_model_page(self) -> dict:
        def work():
            if not self._found or not self._found.page or not webbrowser.open(self._found.page):
                raise OSError("browser")
        return self._call(work, "page_failed")

    def _is_model(self, name: str) -> bool:
        return any(model["name"] == name for model in self._setup.models())

    def remove(self, name: str) -> dict:
        def work():
            if self._setup.running:
                raise RuntimeError("installing")
            if self._ready and self._client.ask("/v1/desktop/state")["activeJobs"]:
                raise RuntimeError("translating")
            if name == "translations":
                self._client.ask("/v1/cache", method="DELETE", timeout=60)
            elif name == "unused":
                self._setup.remove_unused()
            elif self._is_model(name):
                self._setup.remove_model(name)
            else:
                self._installer.remove(name)
        return self._call(work, "remove_failed")

    # Translation
    def providers(self) -> list | None:
        """Whether each translation service can be used. Asking the installed programs takes a while."""
        try:
            return self._client.ask("/v1/providers", timeout=30)
        except (OSError, ValueError):
            return None

    def set_reading(self, values: dict) -> dict:
        def work():
            self._last["reading"] = self._client.ask("/v1/settings/reading", values)["settings"]
        return self._call(work, "save_failed")

    # Signing in to translation services. The page never gets an address of a sign-in or a token.
    def sign_in(self, service: str, other_account: bool = False) -> dict:
        def work():
            address = self._client.ask(f"/v1/desktop/logins/{quote(service, safe='')}", {"otherAccount": bool(other_account)}, timeout=20).get("address")
            if address and not webbrowser.open(address):
                self.cancel_sign_in(service)
                raise OSError(interface.section("app")["error"]["page_failed"])
        return self._call(work, "refused")

    def cancel_sign_in(self, service: str) -> dict:
        return self._call(lambda: self._client.ask(f"/v1/desktop/logins/{quote(service, safe='')}/cancel", {}), "refused")

    def sign_out(self) -> dict:
        """End the ChatGPT login. OpenAI is asked a few times, so this can take a while."""
        return self._call(lambda: self._client.ask("/v1/desktop/logins/chatgpt", method="DELETE", timeout=90), "refused")

    def models(self, service: str) -> dict:
        """The models of the user's account with their efforts."""
        return self._call(lambda: {"models": self._client.ask(f"/v1/desktop/logins/{quote(service, safe='')}/models", timeout=30)}, "refused")

    def chatgpt_welcomed(self) -> dict:
        return self._call(lambda: self._client.ask("/v1/desktop/logins/chatgpt/welcomed", {}) and None, "refused")

    def open_page(self, name: str) -> dict:
        def work():
            address = PAGES[name].replace("{language}", interface.locales()[interface.language()]["language"]["tag"])
            if not webbrowser.open(address):
                raise OSError(address)
        return self._call(work, "page_failed")

    # Settings
    def set_idle_release(self, seconds: int) -> dict:
        """Free the models after a pause of this many seconds, or never with 0."""
        def work():
            answer = self._client.ask("/v1/desktop/idle-release", {"enabled": True, "seconds": int(seconds)} if seconds else {"enabled": False})
            self._last["idleReleaseEnabled"], self._last["idleReleaseSeconds"] = answer["enabled"], answer["seconds"]
        return self._call(work, "save_failed")

    def set_auto_update(self, enabled: bool) -> dict:
        def work():
            answer = self._client.ask("/v1/settings/updates", {"auto_update_enabled": bool(enabled)})
            self._last["autoUpdateEnabled"] = answer["autoUpdateEnabled"]
        return self._call(work, "save_failed")

    def open_logs(self) -> dict:
        return self._call(lambda: open_folder(logs_dir(self._root)), "folder_failed")
