"""Entry point of the program: the window, the engine process and the release checks."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app_paths import (
    SERVER_PORT, TITLE, components_file, engine_environment, frozen, language_file, local_dir, logs_dir, prepare_files, source_dir, ui_dir,
    uses_installed_engine,
)
from engine_process import Engine, run_engine
from win32_process import Job, claim

if not frozen():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))


def engine_program(root: Path) -> list[str]:
    """The installed Python with this file; without the user's own packages and Python settings."""
    python = str(root / "engine" / "python.exe") if uses_installed_engine() else sys.executable
    return [python, "-s", "-E", str(source_dir() / "desktop" / "windows_launcher.py")]


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def build_api(root: Path, port: int):
    from app.core import interface

    interface.keep_in(language_file(root))
    if frozen():
        interface.follow_setup(Path(sys.executable).with_name("language.txt"))
    # Imported here: the engine process needs none of this.
    from app_api import AppApi
    from components import ComponentInstaller
    from engine_supervisor import EngineSupervisor
    from local_services import LocalServiceInstaller

    engine = EngineSupervisor(lambda channel: [*engine_program(root), "--engine", channel, str(port)],
                              lambda: {**engine_environment(root), "WIT_WINDOW_PROCESS": str(os.getpid())})
    # Its only handle stays open until this program ends, which ends an unfinished installation.
    job = Job.create()
    services = LocalServiceInstaller(root, job)
    setup = ComponentInstaller(root, components_file(), services, check=lambda: check_engine(root, job), before=engine.stop,
                               after=lambda complete: api._setup_ended(complete))
    api = AppApi(root, engine, services, setup, port, own_engine=not uses_installed_engine())
    return api


def run_engine_check(root: Path, output: Path, job: Job | None = None, seconds: float = 600) -> dict:
    """Run every model once in the installed engine. The first run is slow, so users do not wait for it later."""
    output.unlink(missing_ok=True)
    process = subprocess.Popen(
        [*engine_program(root), "--smoke-test", str(output.absolute())], env={**os.environ, **engine_environment(root), "WIT_DESKTOP_HOME": str(root)},
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=0x08000000)
    if job is not None:
        job.add(int(process._handle))  # type: ignore[attr-defined]
    try:
        process.wait(seconds)
        return json.loads(output.read_text(encoding="utf-8"))
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        return {"error": f"{type(error).__name__} ({process.poll()})"}
    finally:
        if process.poll() is None:
            process.kill()


def check_engine(root: Path, job: Job) -> None:
    from components import SetupError

    logs_dir(root).mkdir(parents=True, exist_ok=True)
    result = run_engine_check(root, logs_dir(root) / "engine-check.json", job)
    if result.get("error"):
        raise SetupError("check", str(result["error"]))


def smoke_test(output_path: Path) -> int:
    """Check the engine without reusing or stopping a running release."""
    root, output_path = local_dir(), output_path.absolute()
    if frozen():
        prepare_files(root)
        return 1 if run_engine_check(root, output_path).get("error") else 0
    try:
        port = free_port()
        engine = Engine(root)
        ready = threading.Event()
        thread = threading.Thread(target=engine.run, args=(port, ready.set), daemon=True)
        thread.start()
        try:
            if not ready.wait(60):
                raise RuntimeError("The engine did not start")
            from app_api import EngineClient
            client = EngineClient(root, port)
            result = {
                "health": client.ask("/health"), "modelCount": len(client.ask("/v1/models/ocr")),
                "inpainting": inpainting_smoke_test(), "reading": reading_smoke_test(),
                "ocr": ocr_smoke_test(engine.application.state.services.ocr_manager), "testPort": port,
                "ollamaModel": engine.application.state.services.settings.ollama_model,
            }
        finally:
            engine.server.should_exit = True
            thread.join(15)
        code = 0
    except Exception as error:
        result, code = {"error": str(error), "traceback": traceback.format_exc()}, 1
    output_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return code


def inpainting_smoke_test() -> dict:
    """Exercise the bundled native runtime and model, not just file presence."""
    import numpy as np

    from app.ocr.local_inpainting import LocalBackgroundInpainter, MODEL_SHA256

    pixels = np.full((80, 100, 3), (155, 185, 210), dtype=np.uint8)
    pixels[30:44, 40:54] = 0
    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[28:46, 38:56] = 255
    engine = LocalBackgroundInpainter(pixels, [])
    if not engine.available:
        return {"status": "not_bundled"}
    try:
        restored = engine.restore(pixels, mask, 0, 0)
        if not np.array_equal(restored[mask == 0], pixels[mask == 0]):
            raise RuntimeError("Redrawing changed pixels outside the mask")
        if float(restored[30:44, 40:54].mean()) < 100:
            raise RuntimeError("The erased place was not redrawn")
        return {"status": "ok", "sha256": MODEL_SHA256, "unmaskedPixelsUnchanged": True}
    finally:
        engine.close()


def reading_smoke_test() -> dict:
    """Open the bundled Japanese reading model and run it once."""
    from PIL import Image

    from app.ocr import speech_reader

    if not speech_reader.installed():
        return {"status": "not_bundled"}
    try:
        if speech_reader.shared_reader().read(Image.new("RGB", (60, 120), "white"))[0]:
            raise RuntimeError("The Japanese model read letters in an empty picture")
        return {"status": "ok", "sha256": speech_reader.MODEL_SHA256}
    finally:
        speech_reader.release_shared_reader()


def ocr_smoke_test(manager) -> dict:
    """Load the page reader as for a Japanese page and let it read a drawn word."""
    if not (manager.model_root / "official_models").is_dir():
        return {"status": "not_installed"}
    import asyncio

    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    page = Image.new("RGB", (640, 480), "white")
    ImageDraw.Draw(page).text((120, 180), "HELLO 2026", fill="black", font=ImageFont.load_default(72))

    async def read() -> str:
        async with manager.acquire("japanese") as reader:
            result = await asyncio.to_thread(reader.predict, np.asarray(page)[:, :, ::-1].copy())
            await manager.supplementary_detector("japanese")
        await manager.unload("japanese")
        return " ".join(result[0]["rec_texts"])

    text = asyncio.run(read())
    if "HELLO" not in text.upper():
        raise RuntimeError(f"Reading failed: {text!r}")
    return {"status": "ok", "device": manager.device}


def window_smoke_test(output_path: Path) -> int:
    """Open the real window outside the screen with its own engine and read the page."""
    from app_window import open_window

    result: dict = {}
    api = build_api(local_dir(), free_port())

    def look(window) -> None:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            result["title"] = window.evaluate_js("document.querySelector('h1')?.textContent")
            result["engine"] = window.evaluate_js("document.documentElement.dataset.engine")
            # Without an installed engine, the first screen of the installation is all there is.
            if result["engine"] in ("ready", "setup"):
                return
            time.sleep(0.5)

    try:
        api._start()
        open_window("Window check", ui_dir() / "index.html", api, test=look)
        result["window"] = "ok" if result.get("title") else "empty"
        result["server"] = "ok" if result.get("engine") == "ready" else "not_installed" if result.get("engine") == "setup" else str(result.get("engine"))
    except Exception as error:
        result.update(error=str(error), traceback=traceback.format_exc())
    finally:
        api._stop()
    output_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return 0 if result.get("window") == "ok" and result.get("server") in ("ok", "not_installed") else 1


def only_program(root: Path, title: str, seconds: float = 25) -> bool:
    """Whether to go on. A second start shows the open window; one that is just closing is awaited."""
    from app_window import show_existing

    name = "WebImageTranslator-" + hashlib.sha256(str(root).lower().encode()).hexdigest()[:16]
    deadline = time.monotonic() + seconds
    while not claim(name):
        if show_existing(title) or time.monotonic() >= deadline:
            return False
        time.sleep(0.2)
    return True


def run_app() -> int:
    from app_window import WindowUnavailable, open_window, show_error

    from app.core import interface

    root = local_dir()
    if not only_program(root, TITLE):
        return 0
    if not os.environ.get("WIT_DESKTOP_HOME"):
        claim("WebImageTranslator-app")  # The setup program looks for this name before it changes files.
    logs_dir(root).mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(logs_dir(root) / "window.log", maxBytes=500_000, backupCount=1, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logging.basicConfig(level=logging.WARNING, handlers=[handler])
    api = build_api(root, SERVER_PORT)
    # The window opens at once; copying files and starting the engine go on behind it.
    threading.Thread(target=api._start, name="start-engine", daemon=True).start()
    try:
        open_window(TITLE, ui_dir() / "index.html", api)
        return 0
    except WindowUnavailable:
        show_error(TITLE, interface.section("app")["native"]["noWebView"])
        return 1
    except Exception as error:
        logging.getLogger("window").exception("The window ended with an error")
        show_error(TITLE, interface.section("app")["native"]["windowFailed"].replace("{detail}", str(error)))
        return 1
    finally:
        api._stop()


def main(arguments: list[str]) -> int:
    match arguments:
        case ["--engine", channel, port]:
            return run_engine(channel, int(port))
        case ["--smoke-test", output]:
            return smoke_test(Path(output))
        case ["--window-smoke-test", output]:
            return window_smoke_test(Path(output))
    return run_app()


if __name__ == "__main__":
    code = main(sys.argv[1:])
    logging.shutdown()
    # Threads of the native libraries must not keep the process, and its GPU memory, alive.
    os._exit(code)
