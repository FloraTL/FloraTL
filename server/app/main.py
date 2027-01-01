from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router, start_local_service
from app.api.desktop import router as desktop_router
from app.api.fonts import router as fonts_router
from app.api.glossary import router as glossary_router
from app.core import interface
from app.core.earlier_lines import EarlierLines
from app.core.glossary import NameGlossaryStore
from app.cache.sqlite_cache import SQLiteCache
from app.core.chatgpt_login import ChatGPTLogin
from app.core.config import Settings, get_settings
from app.core.errors import ServiceError
from app.core.fonts import FontStore
from app.core.jobs import JobRegistry
from app.core.local_translators import LocalTranslators
from app.core.preferences import RuntimePreferences
from app.core.secret_store import SecretStore
from app.core.start_request import StartRequest
from app.core.warm_models import IdleReleaser
from app.ocr.local_inpainting import release_shared_session
from app.ocr.detector import OCRDetector
from app.ocr.manager import OCRModelManager
from app.ocr.speech_reader import release_shared_reader
from app.translators.antigravity import AntigravityProvider
from app.translators.chatgpt import ChatGPTProvider
from app.translators.cli_provider import ProgramSignIn
from app.translators.libretranslate import LibreTranslateProvider
from app.translators.manager import TranslatorManager
from app.translators.local_ai import LocalAIProvider


logging.basicConfig(level=logging.INFO, format='{"time":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","message":"%(message)s"}')
logger = logging.getLogger(__name__)


@dataclass
class Services:
    settings: Settings
    cache: SQLiteCache
    translators: TranslatorManager
    ocr_manager: OCRModelManager
    ocr_detector: OCRDetector
    jobs: JobRegistry
    preferences: RuntimePreferences
    glossary: NameGlossaryStore
    fonts: FontStore
    secrets: SecretStore
    sign_ins: dict[str, ProgramSignIn]
    earlier_lines: EarlierLines = field(default_factory=EarlierLines)


def build_services(settings: Settings) -> Services:
    interface.keep_in(settings.data_dir / "language.json")
    cache = SQLiteCache(settings.cache_path)
    preferences = RuntimePreferences(settings.preferences_path)
    secrets = SecretStore(settings.data_dir / "secrets")
    providers = {
        "libretranslate": LibreTranslateProvider(settings.libretranslate_url, settings.request_timeout_seconds),
        "ollama": LocalAIProvider(settings.ollama_url, settings.ollama_model, max(settings.request_timeout_seconds, 90),
                                  lambda: preferences.reading),
    }

    def choice(service: str) -> Callable[[], tuple[str, str]]:
        return lambda: (str(preferences.reading[f"{service}Model"]), str(preferences.reading[f"{service}Effort"]))

    programs = {
        "antigravity": AntigravityProvider(
            choice("antigravity"), lambda model, effort: preferences.set_reading({"antigravityModel": model, "antigravityEffort": effort}),
            settings.data_dir / "antigravity", settings.antigravity_path),
    }
    providers |= programs
    login = ChatGPTLogin(secrets)
    providers["chatgpt"] = ChatGPTProvider(login, preferences)
    login.when_signed_in = providers["chatgpt"].models
    ocr_manager = OCRModelManager(settings.ocr_max_loaded_models, settings.ocr_idle_unload_seconds, settings.ocr_model_dir,
                                  device=settings.ocr_device or None)
    return Services(settings, cache, TranslatorManager(providers, cache, lambda: preferences.reading["setPhrases"] is True), ocr_manager, OCRDetector(ocr_manager, cache), JobRegistry(), preferences, NameGlossaryStore(settings.data_dir / 'name-glossaries.sqlite3'), FontStore(settings.data_dir / 'fonts'),
                    secrets, {service: ProgramSignIn(provider) for service, provider in programs.items()})


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        config.ensure_data_dir()
        # The key of the Gemini API, which 0.5.7 no longer uses.
        await asyncio.to_thread(app.state.services.secrets.delete, "gemini")
        await app.state.services.cache.initialize()
        await app.state.services.preferences.initialize()
        if config.model_keep_warm_seconds > 0:
            app.state.idle_releaser.delay = app.state.services.preferences.idle_release_seconds or config.model_keep_warm_seconds
        app.state.services.ocr_manager.configure_auto_updates(app.state.services.preferences.auto_update_enabled)
        yield
        stand_in = app.state.local_translators.stand_in.pending
        app.state.local_translators.cancel()
        if app.state.idle_releaser.pending or stand_in:
            app.state.idle_releaser.cancel()
            await app.state.services.translators.providers["ollama"].unload_model()
        for provider in app.state.services.translators.providers.values():
            if hasattr(provider, "close"):
                await provider.close()
        release_shared_session()
        release_shared_reader()
        await app.state.services.ocr_manager.close()

    app = FastAPI(title="Floranslate", version="0.1.0", lifespan=lifespan, docs_url="/docs")
    app.state.services = build_services(config)

    async def start_fallback(provider: str) -> None:
        app.state.local_translators.borrow(provider)
        await start_local_service(app, provider)

    app.state.services.translators.start_fallback = start_fallback

    async def free_translator(name: str) -> None:
        manager = getattr(app.state, "local_service_manager", None)
        if name == "ollama":
            ollama = app.state.services.translators.providers["ollama"]
            if await ollama.is_loaded() and await ollama.unload_model():
                logger.info("Freed the translation model, which is not chosen any more")
        elif getattr(manager, "libretranslate_started", False):
            await asyncio.to_thread(manager.stop_libretranslate)
            logger.info("Stopped LibreTranslate, which is not chosen any more")

    app.state.local_translators = LocalTranslators(
        config.stand_in_keep_warm_seconds, free_translator, lambda: str(app.state.services.preferences.reading["provider"]))

    async def release_idle_models() -> None:
        current = app.state.services
        await current.translators.providers["ollama"].unload_model()
        await current.ocr_manager.unload_all()
        await asyncio.to_thread(release_shared_session)
        await asyncio.to_thread(release_shared_reader)
        local_services = getattr(app.state, "local_service_manager", None)
        if local_services is not None:
            await asyncio.to_thread(local_services.stop_libretranslate)

    app.state.translation_switch = asyncio.Lock()
    # The desktop program sets this to start itself again without any model library.
    app.state.restart_app = None
    # Whether anything of the local models is still in memory, also only their libraries.
    app.state.holds_models = lambda: False
    # Brings the desktop window to the front; the number tells one request from the next.
    app.state.show_window = None
    # Puts the pairing token where only the extension can read it.
    app.state.share_code = None
    app.state.wanted_screen = {"name": "", "work": "", "number": 0}
    app.state.extension_seen_at = app.state.extension_refused_at = 0.0
    app.state.start_request = StartRequest()
    # A waiting extension must not hold up the end of the engine.
    app.state.is_stopping = lambda: False
    app.state.idle_releaser = IdleReleaser(
        config.model_keep_warm_seconds, release_idle_models, lambda: app.state.services.jobs.active_count > 0,
        lambda: app.state.services.preferences.idle_release_enabled,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"chrome-extension://.*",
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Pairing-Token"],
    )

    @app.exception_handler(ServiceError)
    async def service_error_handler(_: Request, exc: ServiceError):
        return JSONResponse(status_code=exc.status_code, content={"error": {"code": exc.code, "message": exc.message, "detail": exc.detail}})

    app.include_router(router)
    app.include_router(glossary_router)
    app.include_router(desktop_router)
    app.include_router(fonts_router)
    return app


app = create_app()
