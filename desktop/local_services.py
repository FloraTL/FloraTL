from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import psutil
from app.core.interface import say
from app.core.local_model import LOCAL_MODELS, LocalModel
from app_paths import OLLAMA_URL
from components import Component, fetch


if TYPE_CHECKING:
    from win32_process import Job

StatusCallback = Callable[[str], None]
CREATE_NO_WINDOW = 0x08000000
UV = Component(
    name="uv", version="0.12.5", kind="uv", part="libretranslate", size=20329591,
    url="https://github.com/astral-sh/uv/releases/download/0.12.5/uv-x86_64-pc-windows-msvc.zip",
    sha256="4c4d49d8738847d9b71ba319e49a5688c93eac0fe6204b1df24e98528dddf39a",
)
LIBRETRANSLATE = "libretranslate==1.9.6"


class LocalServiceError(RuntimeError):
    pass


class LocalServiceManager:
    """Start and stop the installed local translation services. The engine uses only this part."""

    def __init__(self, runtime_dir: Path, job: Job | None = None):
        # Ends what this program starts together with it, also after a crash.
        self._job = job
        self.runtime_dir = runtime_dir.resolve()
        self.services_dir = self.runtime_dir / "services"
        self.downloads_dir = self.services_dir / "downloads"
        self.logs_dir = self.runtime_dir / "logs"
        self.ollama_dir = self.services_dir / "ollama"
        self.ollama_models_dir = self.ollama_dir / "models"
        self.uv_dir = self.services_dir / "uv"
        self.libre_dir = self.services_dir / "libretranslate"
        self.libre_venv_dir = self.libre_dir / ".venv"
        self.argos_dir = self.libre_dir / "argos"
        self._ollama_process: subprocess.Popen | None = None
        self._libre_process: subprocess.Popen | None = None
        self._ollama_lock = threading.Lock()
        self._libre_lock = threading.Lock()
        for path in (self.downloads_dir, self.logs_dir, self.ollama_models_dir, self.uv_dir, self.libre_dir):
            path.mkdir(parents=True, exist_ok=True)

    @property
    def ollama_exe(self) -> Path:
        direct = self.ollama_dir / "ollama.exe"
        if direct.is_file():
            return direct
        found = next(self.ollama_dir.rglob("ollama.exe"), None)
        return found or direct

    def _manifest_of(self, name: str) -> Path:
        name, tag = name.split(":")
        # Ollama puts what it registers itself into the second folder and reads both.
        by_ollama = self.ollama_models_dir / "manifests-v2" / "ollama.com" / "library" / name / tag
        return by_ollama if by_ollama.is_file() else self.ollama_models_dir / "manifests" / "registry.ollama.ai" / "library" / name / tag

    def _manifests(self) -> list[tuple[Path, Path]]:
        """Every entry with the folder it is listed in."""
        folders = [self.ollama_models_dir / name for name in ("manifests", "manifests-v2")]
        return [(folder, path) for folder in folders for path in sorted(folder.rglob("*")) if path.is_file()]

    def has_model(self, name: str) -> bool:
        return self._manifest_of(name).is_file()

    @property
    def _own_models_path(self) -> Path:
        return self.ollama_models_dir / "own-models.json"

    def own_models(self) -> dict[str, dict]:
        """What is known about the models that the user brought."""
        try:
            known = json.loads(self._own_models_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {name: about for name, about in known.items() if self.has_model(name)}

    def own_model_sizes(self) -> dict[str, int]:
        return {name: about["bytes"] for name, about in self.own_models().items()}

    @property
    def ollama_started(self) -> bool:
        return self._ollama_process is not None

    @property
    def libretranslate_started(self) -> bool:
        return self._libre_process is not None

    @property
    def uv_exe(self) -> Path:
        return self.uv_dir / "uv.exe"

    @property
    def libre_exe(self) -> Path:
        return self.libre_venv_dir / "Scripts" / "libretranslate.exe"

    @staticmethod
    def _healthy(url: str, timeout: float = 2.0) -> bool:
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Floranslate"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return 200 <= response.status < 500
        except (OSError, urllib.error.URLError):
            return False

    def _service_environment(self) -> dict[str, str]:
        environment = os.environ.copy()
        environment.update(
            {
                "OLLAMA_HOST": OLLAMA_URL.removeprefix("http://"),
                "OLLAMA_MODELS": str(self.ollama_models_dir),
                "OLLAMA_CONTEXT_LENGTH": "4096",
                "OLLAMA_KEEP_ALIVE": "5m",
                "OLLAMA_MAX_LOADED_MODELS": "1",
                "OLLAMA_NUM_PARALLEL": "1",
                "OLLAMA_FLASH_ATTENTION": "1",
                "OLLAMA_KV_CACHE_TYPE": "q8_0",
                "OLLAMA_MAX_QUEUE": "64",
                "OLLAMA_NO_CLOUD": "1",
                "UV_CACHE_DIR": str(self.uv_dir / "cache"),
                "UV_PYTHON_INSTALL_DIR": str(self.uv_dir / "python"),
                "UV_PYTHON_BIN_DIR": str(self.uv_dir / "python-bin"),
                "UV_NO_MODIFY_PATH": "1",
                "XDG_DATA_HOME": str(self.argos_dir / "data"),
                "XDG_CONFIG_HOME": str(self.argos_dir / "config"),
                "XDG_CACHE_HOME": str(self.argos_dir / "cache"),
                "ARGOS_PACKAGES_DIR": str(self.argos_dir / "packages"),
                "ARGOS_DEVICE_TYPE": "cpu",
            }
        )
        cuda_v13 = self.ollama_dir / "lib" / "ollama" / "cuda_v13"
        nvidia_smi = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32" / "nvidia-smi.exe"
        cuda_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip().lower()
        if (
            cuda_v13.is_dir()
            and nvidia_smi.is_file()
            and not os.environ.get("OLLAMA_LLM_LIBRARY")
            # A PC that reads on the CPU may have an older card, which needs another library.
            and os.environ.get("WIT_OCR_DEVICE") != "cpu"
            and cuda_devices not in {"-1", "none"}
        ):
            # Ollama's automatic Windows GPU discovery takes roughly three
            # seconds before every short-lived service start.
            # Its documented backend override skips that probe. Keep automatic
            # discovery on non-NVIDIA systems so CPU/AMD fallback still works.
            environment["OLLAMA_LLM_LIBRARY"] = "cuda_v13"
        return environment

    def _tie(self, process: subprocess.Popen) -> None:
        if self._job is not None:
            self._job.add(int(process._handle))  # type: ignore[attr-defined]

    def _start_process(self, command: list[str], log_name: str, extra: dict[str, str] | None = None) -> subprocess.Popen:
        log_path = self.logs_dir / log_name
        log = log_path.open("a", encoding="utf-8", errors="replace")
        try:
            process = subprocess.Popen(
                command,
                cwd=Path(command[0]).parent,
                env={**self._service_environment(), **(extra or {})},
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=CREATE_NO_WINDOW,
            )
            self._tie(process)
            return process
        finally:
            log.close()

    @staticmethod
    def _wait_until_ready(
        url: str,
        process: subprocess.Popen | None,
        timeout: float,
        service_name: str,
        callback: StatusCallback | None = None,
        progress_range: tuple[int, int] | None = None,
        poll_interval: float = 0.5,
    ) -> None:
        deadline = time.monotonic() + timeout
        last_progress = -1
        while time.monotonic() < deadline:
            if LocalServiceManager._healthy(url):
                return
            if process is not None and process.poll() is not None:
                raise LocalServiceError(say("install.ended", service=service_name))
            if callback and progress_range:
                elapsed = timeout - max(0.0, deadline - time.monotonic())
                start, end = progress_range
                progress = min(end, start + int((end - start) * min(0.95, elapsed / max(1.0, timeout * 0.35))))
                if progress > last_progress:
                    callback(say("install.models", percent=progress, service=service_name))
                    last_progress = progress
            time.sleep(poll_interval)
        raise LocalServiceError(say("install.startTimeout", service=service_name))

    def start_ollama(self) -> str:
        with self._ollama_lock:
            if self._healthy(f"{OLLAMA_URL}/api/tags"):
                return "running"
            if not self.ollama_exe.is_file():
                return "not installed"
            self._ollama_process = self._start_process([str(self.ollama_exe), "serve"], "ollama.log")
            self._wait_until_ready(
                f"{OLLAMA_URL}/api/tags",
                self._ollama_process,
                45,
                "Ollama",
                poll_interval=0.1,
            )
            return "running"

    def start_libretranslate(
        self,
        timeout: float = 300,
        callback: StatusCallback | None = None,
        progress_range: tuple[int, int] | None = None,
    ) -> str:
        with self._libre_lock:
            if self._healthy("http://127.0.0.1:5000/languages"):
                return "running"
            if not self.libre_exe.is_file():
                return "not installed"
            command = [
                str(self.libre_exe),
                "--host",
                "127.0.0.1",
                "--port",
                "5000",
                "--load-only",
                "en,ko,ja,zh",
            ]
            self._libre_process = self._start_process(command, "libretranslate.log")
            self._wait_until_ready(
                "http://127.0.0.1:5000/languages",
                self._libre_process,
                timeout,
                "LibreTranslate",
                callback,
                progress_range,
            )
            return "running"

    @staticmethod
    def _stop_owned_process(process: subprocess.Popen | None) -> None:
        if process is None or process.poll() is not None:
            return
        subprocess.run(
            ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=CREATE_NO_WINDOW,
            check=False,
        )
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()

    @staticmethod
    def _portable_process_ids(executable: Path) -> set[int]:
        """Find only processes running the executable inside this app runtime."""
        try:
            target = os.path.normcase(str(executable.resolve()))
        except OSError:
            return set()
        matches: set[int] = set()
        for process in psutil.process_iter(["pid", "exe"]):
            try:
                running = process.info.get("exe")
                if running and os.path.normcase(str(Path(running).resolve())) == target:
                    matches.add(int(process.info["pid"]))
            except (OSError, psutil.Error):
                continue
        return matches

    @staticmethod
    def _private_process_ids(directory: Path) -> set[int]:
        """Find processes whose executable lives below an app-private folder."""
        try:
            root = os.path.normcase(str(directory.resolve()))
        except OSError:
            return set()
        matches: set[int] = set()
        for process in psutil.process_iter(["pid", "exe"]):
            try:
                running = process.info.get("exe")
                if not running:
                    continue
                executable = os.path.normcase(str(Path(running).resolve()))
                if os.path.commonpath((root, executable)) == root:
                    matches.add(int(process.info["pid"]))
            except (OSError, ValueError, psutil.Error):
                continue
        return matches

    @classmethod
    def _stop_portable_processes(cls, executable: Path) -> bool:
        pids = cls._portable_process_ids(executable)
        for pid in pids:
            subprocess.run(
                ["taskkill.exe", "/PID", str(pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=CREATE_NO_WINDOW,
                check=False,
            )
        return bool(pids)

    @classmethod
    def _stop_private_processes(cls, directory: Path, timeout: float = 8.0) -> bool:
        """Stop and verify every executable launched from a private service tree.

        Recent Ollama builds run the CUDA model in
        ``lib/ollama/llama-server.exe``. It can briefly outlive or detach from
        ``ollama.exe``, so matching only the top-level executable leaves VRAM
        allocated. Re-scan until the complete private tree is empty.
        """
        deadline = time.monotonic() + max(0.0, timeout)
        found = False
        while True:
            pids = cls._private_process_ids(directory)
            if not pids:
                return found
            found = True
            for pid in pids:
                subprocess.run(
                    ["taskkill.exe", "/PID", str(pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=CREATE_NO_WINDOW,
                    check=False,
                )
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.1)

    def stop_libretranslate(self) -> bool:
        with self._libre_lock:
            process = self._libre_process
            if process is not None:
                self._stop_owned_process(process)
            stopped = self._stop_portable_processes(self.libre_exe)
            # The Windows console shim can exit before its isolated Python
            # child. This interpreter lives only inside our private venv.
            stopped = self._stop_portable_processes(
                self.libre_venv_dir / "Scripts" / "python.exe"
            ) or stopped
            self._libre_process = None
            return stopped or (process is not None and process.poll() is not None)

    def stop_ollama(self) -> bool:
        """Stop app-private Ollama trees, including a detached orphan runner."""
        with self._ollama_lock:
            process = self._ollama_process
            if process is not None:
                self._stop_owned_process(process)
            stopped = self._stop_private_processes(self.ollama_dir)
            self._ollama_process = None
            return stopped or (process is not None and process.poll() is not None)

    def stop(self) -> None:
        self.stop_libretranslate()
        self.stop_ollama()


class LocalServiceInstaller(LocalServiceManager):
    """Install and remove local translation services without changing the system Python or PATH."""

    def __init__(self, runtime_dir: Path, job: Job | None = None):
        super().__init__(runtime_dir, job)
        self._install_process: subprocess.Popen | None = None
        self._install_lock = threading.Lock()

    @staticmethod
    def _safe_extract(archive: Path, destination: Path) -> None:
        destination.mkdir(parents=True, exist_ok=True)
        root = destination.resolve()
        with zipfile.ZipFile(archive) as zipped:
            for member in zipped.infolist():
                target = (destination / member.filename).resolve()
                if target != root and root not in target.parents:
                    raise LocalServiceError("The archive holds an unsafe path")
            zipped.extractall(destination)

    def _run_install_command(
        self,
        command: list[str],
        log_name: str,
        callback: StatusCallback,
        status: str,
        timeout: float,
        overall_range: tuple[int, int] | None = None,
    ) -> None:
        log_path = self.logs_dir / log_name
        start_percent, end_percent = overall_range or (0, 0)
        callback(say("install.step", percent=start_percent, text=status) if overall_range else status)
        try:
            with log_path.open("a", encoding="utf-8", errors="replace") as log:
                log.write(f"\n> {' '.join(command)}\n")
                log.flush()
                process = subprocess.Popen(
                    command,
                    cwd=self.services_dir,
                    env=self._service_environment(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=CREATE_NO_WINDOW,
                )
                self._install_process = process
                self._tie(process)
                started = time.monotonic()
                output_queue: queue.Queue[str] = queue.Queue()

                def read_output() -> None:
                    assert process.stdout is not None
                    for output_line in process.stdout:
                        output_queue.put(output_line)

                reader = threading.Thread(target=read_output, name="local-install-output", daemon=True)
                reader.start()
                milestone = start_percent
                while process.poll() is None:
                    now = time.monotonic()
                    if now - started > timeout:
                        process.terminate()
                        raise LocalServiceError(say("install.timeout", path=log_path))
                    while not output_queue.empty():
                        line = output_queue.get_nowait()
                        log.write(line)
                        log.flush()
                        if overall_range:
                            lowered = line.lower()
                            fraction = 0.1
                            if "resolved" in lowered:
                                fraction = 0.25
                            elif "downloaded" in lowered:
                                fraction = 0.58
                            elif "prepared" in lowered:
                                fraction = 0.72
                            elif "installed" in lowered:
                                fraction = 0.93
                            candidate = start_percent + round((end_percent - start_percent) * fraction)
                            if candidate > milestone:
                                milestone = candidate
                                summary = re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
                                callback(say("install.line", percent=milestone, text=summary) if summary else say("install.step", percent=milestone, text=status))
                    time.sleep(0.25)
                reader.join(timeout=2)
                while not output_queue.empty():
                    log.write(output_queue.get_nowait())
                if process.returncode != 0:
                    raise LocalServiceError(say("install.failed", path=log_path))
                if overall_range:
                    callback(say("install.stepDone", percent=end_percent, text=status))
        finally:
            self._install_process = None

    @staticmethod
    def _ollama_json(address: str, path: str, payload: dict) -> dict:
        request = urllib.request.Request(
            address + path, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                result = json.load(response)
        except urllib.error.HTTPError as error:
            raise LocalServiceError(say("install.modelFailed", detail=error.read(500).decode("utf-8", "replace"))) from error
        if not isinstance(result, dict) or result.get("error"):
            raise LocalServiceError(say("install.modelFailed", detail=result.get("error") if isinstance(result, dict) else result))
        return result

    def _weights(self, sha256: str) -> Path:
        return self.ollama_models_dir / "blobs" / f"sha256-{sha256}"

    def has_weights(self, sha256: str) -> bool:
        return self._weights(sha256).is_file()

    def _manifest(self, sha256: str) -> Path:
        return self._manifest_of(LOCAL_MODELS[sha256].name)

    def has_translation_model(self, sha256: str) -> bool:
        try:
            return self.has_weights(sha256) and sha256 in self._manifest(sha256).read_text(encoding="utf-8")
        except OSError:
            return False

    def remove_translation_model(self, sha256: str) -> None:
        """Delete the weights and every name they have."""
        self._delete_weights(sha256)
        self._manifest(sha256).unlink(missing_ok=True)
        for _, path in self._manifests():
            if sha256 in path.read_text(encoding="utf-8", errors="replace"):
                path.unlink()

    def add_own_model(self, weights: Path | None, sha256: str, name: str, about: dict) -> None:
        """Let Ollama find out the dialogue format of a file and see that the model answers."""
        blobs = self.ollama_models_dir / "blobs"
        blobs.mkdir(parents=True, exist_ok=True)
        if weights is not None:
            os.replace(weights, self._weights(sha256))
        try:
            with self._ollama_for_setup() as address:
                self._ollama_json(address, "/api/create", {"model": name, "files": {"model.gguf": f"sha256:{sha256}"}, "stream": False})
                # On the processor, because a page may be using the graphics card.
                self._ollama_json(address, "/api/generate", {
                    "model": name, "prompt": "Hello", "stream": False, "keep_alive": 0, "options": {"num_gpu": 0, "num_ctx": 512, "num_predict": 4}})
            if sha256 not in self._manifest_of(name).read_text(encoding="utf-8"):
                raise LocalServiceError(say("install.otherModel"))
        except Exception:
            self._forget_manifest(name, {sha256})
            raise
        self._remember_own({**self.own_models(), name: about})

    def _remember_own(self, models: dict[str, dict]) -> None:
        temporary = self._own_models_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(models, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, self._own_models_path)

    def remove_own_model(self, name: str) -> None:
        """Delete a model that the user brought. A file that another model uses too stays."""
        self.stop_ollama()
        self._forget_manifest(name, set())
        self._remember_own(self.own_models())

    def _forget_manifest(self, name: str, digests: set[str]) -> None:
        """Delete an entry, its files and ``digests``, except what another entry uses."""
        manifest = self._manifest_of(name)
        if manifest.is_file():
            digests = digests | set(re.findall(r"sha256:([0-9a-f]{64})", manifest.read_text(encoding="utf-8")))
            manifest.unlink()
        manifests = [path.read_text(encoding="utf-8", errors="replace") for _, path in self._manifests()]
        for digest in digests:
            if not any(digest in manifest for manifest in manifests):
                self._delete_weights(digest)

    def _delete_weights(self, sha256: str) -> None:
        """A model that is loaded is ended first."""
        for attempt in range(5):
            self.stop_ollama()
            try:
                self._weights(sha256).unlink(missing_ok=True)
                break
            except PermissionError:  # Windows frees the files of an ended program a moment later.
                if attempt == 4:
                    raise
                time.sleep(0.5)

    def unpack_ollama(self, archive: Path) -> None:
        """Replace the program and keep the models beside it. The old one works until the new one is unpacked."""
        fresh = self.services_dir / "ollama-new"
        if fresh.exists():
            shutil.rmtree(fresh)
        self._safe_extract(archive, fresh)
        for attempt in range(5):
            self.stop_ollama()
            try:
                for path in self.ollama_dir.iterdir():
                    if path != self.ollama_models_dir:
                        shutil.rmtree(path) if path.is_dir() else path.unlink()
                break
            except PermissionError:  # Windows frees the files of an ended program a moment later.
                if attempt == 4:
                    raise
                time.sleep(0.5)
        for path in fresh.iterdir():
            os.replace(path, self.ollama_dir / path.name)
        fresh.rmdir()

    def add_translation_model(self, weights: Path | None, sha256: str) -> None:
        """Put checked weights among Ollama's models under our own name and dialogue format.

        ``/api/create`` would write the weights anew, which makes another file
        than the one that was tested, so the entry is written here. An Ollama
        on a free port, which disturbs nothing that runs already, then reads
        it. ``weights`` is None when the file is there already.
        """
        chosen, manifest_path = LOCAL_MODELS[sha256], self._manifest(sha256)
        blobs = self.ollama_models_dir / "blobs"
        blobs.mkdir(parents=True, exist_ok=True)
        if weights is not None:
            os.replace(weights, self._weights(sha256))

        def layer(kind: str, content: bytes) -> dict:
            digest = hashlib.sha256(content).hexdigest()
            (blobs / f"sha256-{digest}").write_bytes(content)
            return {"mediaType": kind, "digest": f"sha256:{digest}", "size": len(content)}

        image = "application/vnd.ollama.image."
        manifest = {
            "schemaVersion": 2, "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
            "config": layer("application/vnd.docker.container.image.v1+json", json.dumps(chosen.config).encode()),
            "layers": [
                {"mediaType": image + "model", "digest": f"sha256:{sha256}", "size": self._weights(sha256).stat().st_size},
                # A model asked with a finished prompt has no template; Ollama then shows the one in the file.
                *([layer(image + "template", chosen.template.encode())] if chosen.template else []),
                layer(image + "params", json.dumps({"stop": chosen.stops}).encode()),
            ],
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        try:
            self._check_translation_model(chosen)
        except Exception:
            manifest_path.unlink(missing_ok=True)
            raise

    @contextmanager
    def _ollama_for_setup(self) -> Iterator[str]:
        """An Ollama on a free port, which disturbs nothing that runs already."""
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            address = f"127.0.0.1:{probe.getsockname()[1]}"
        process = self._start_process([str(self.ollama_exe), "serve"], "ollama-install.log", {"OLLAMA_HOST": address, "OLLAMA_NOPRUNE": "1"})
        address = "http://" + address
        try:
            self._wait_until_ready(f"{address}/api/tags", process, 60, "Ollama", poll_interval=0.1)
            yield address
        finally:
            self._stop_owned_process(process)

    def _check_translation_model(self, chosen: LocalModel) -> None:
        with self._ollama_for_setup() as address:
            installed = self._ollama_json(address, "/api/show", {"model": chosen.name})
        details = installed.get("details", {})
        if ((chosen.template and installed.get("template", "").strip() != chosen.template)
                or details.get("quantization_level") != chosen.quantization
                or details.get("family") != chosen.config["model_family"]):
            raise LocalServiceError(say("install.modelFailed", detail=f"{chosen.label}: format"))
        if chosen.sha256 not in installed.get("modelfile", ""):
            raise LocalServiceError(say("install.otherModel"))

    def _install_uv(self, callback: StatusCallback) -> None:
        if self.uv_exe.is_file():
            return
        archive = fetch(UV, self.downloads_dir, threading.Event(), lambda received: callback(
            say("install.step", percent=round(12 * received / UV.size), text=say("install.uv"))), patience=60)
        with tempfile.TemporaryDirectory(dir=self.downloads_dir) as staging:
            self._safe_extract(archive, Path(staging))
            shutil.copy2(next(Path(staging).rglob("uv.exe")), self.uv_exe)
        archive.unlink()
        callback(say("install.stepDone", percent=18, text=say("install.uv")))

    def install_libretranslate(self, callback: StatusCallback) -> None:
        if not self._install_lock.acquire(blocking=False):
            raise LocalServiceError(say("install.busy"))
        try:
            self._install_uv(callback)
            python_exe = self.libre_venv_dir / "Scripts" / "python.exe"
            if not python_exe.is_file():
                self._run_install_command(
                    [str(self.uv_exe), "venv", "--python", "3.12", str(self.libre_venv_dir)],
                    "libretranslate-install.log",
                    callback,
                    say("install.python"),
                    timeout=1800,
                    overall_range=(18, 42),
                )
            else:
                callback(say("install.stepDone", percent=42, text=say("install.python")))
            self._run_install_command(
                [str(self.uv_exe), "pip", "install", "--python", str(python_exe), LIBRETRANSLATE],
                "libretranslate-install.log",
                callback,
                say("install.libre"),
                timeout=3600,
                overall_range=(42, 72),
            )
            callback(say("install.models", percent=73, service="LibreTranslate"))
            self.start_libretranslate(timeout=1200, callback=callback, progress_range=(73, 99))
            callback(say("install.stepDone", percent=100, text="LibreTranslate"))
        finally:
            self._install_lock.release()

    @property
    def installing(self) -> bool:
        return self._install_lock.locked()

    def installed_models(self) -> list[str]:
        """Names of the downloaded Ollama models, read without starting Ollama."""
        names = []
        for folder, path in self._manifests():
            host, *middle, name, tag = path.relative_to(folder).parts
            owner = [] if host in ("registry.ollama.ai", "ollama.com") else [host]
            names.append("/".join([*owner, *(part for part in middle if part != "library"), name]) + ":" + tag)
        return names

    def ollama_version(self) -> str:
        if not self.ollama_exe.is_file():
            return ""
        try:
            answer = subprocess.run([str(self.ollama_exe), "--version"], env=self._service_environment(), capture_output=True,
                                    text=True, encoding="utf-8", errors="replace", timeout=10, creationflags=CREATE_NO_WINDOW)
        except (OSError, subprocess.SubprocessError):
            return ""
        found = re.search(r"version is (\S+)", answer.stdout + answer.stderr)
        return found[1] if found else ""

    def libretranslate_version(self) -> str:
        found = next((self.libre_venv_dir / "Lib" / "site-packages").glob("libretranslate-*.dist-info"), None)
        return found.name.split("-")[1].removesuffix(".dist") if found else ""

    def remove(self, service: str) -> None:
        """Delete an installed service with its models, or the installation leftovers."""
        if not self._install_lock.acquire(blocking=False):
            raise LocalServiceError(say("install.busy"))
        try:
            if service == "ollama":
                self.stop_ollama()
                folders = [self.ollama_dir]
            elif service == "libretranslate":
                self.stop_libretranslate()
                folders = [self.libre_dir, self.uv_dir]  # uv holds the Python that only LibreTranslate uses.
            elif service == "downloads":
                folders = [self.downloads_dir]
            else:
                raise LocalServiceError(f"Cannot be removed: {service}")
            for folder in folders:
                if folder.exists():
                    shutil.rmtree(folder)
                folder.mkdir(parents=True)
        finally:
            self._install_lock.release()

    def stop(self) -> None:
        """Stop only what was started for an installation; the engine stops its own services."""
        for process in (self._install_process, self._ollama_process, self._libre_process):
            self._stop_owned_process(process)
        self._ollama_process = self._libre_process = None
