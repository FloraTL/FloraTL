from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial as partial_function
from typing import get_args
from urllib.parse import urlsplit

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import TypeAdapter, ValidationError

from app.core.errors import ServiceError, TranslationOffError
from app.core.glossary import WorkContext, automatic_key
from app.core import reading_settings, warm_models
from app.core.interface import language, say
from app.core.languages import offered
from app.core.security import require_pairing_token
from app.models.schemas import (
    CLOUD_RECIPIENTS, Box, ImageRegion, ImageTranslationResponse, OCRPreprocessOptions, OCRResponse, ProviderId,
    TextTranslationRequest, TextTranslationResponse, TranslationItem,
)
from app.ocr.background_text import without_abbreviations, without_background, without_sounds
from app.ocr.latin_lines import is_latin_page, without_illegible
from app.ocr.model_registry import MODELS, model_for_language
from app.ocr.local_inpainting import (
    preload_shared_session, release_graphics_session, release_shared_session, use_graphics_card,
)
from app.ocr.text_replacement import expected_translations, finish_restoration, prepare_image_regions
from app.ocr.restoration_model import GPU_MIB
from app.ocr.printed_readings import readings_for
from app.ocr.reading_order import ReadingDirection, in_reading_order
from app.ocr.restoration_cache import prepare_cached
from app.ocr.speech_reader import release_shared_reader
from app.ocr.partial_page import PartialPage
from app.ocr.preprocessing import load_and_validate_image
from app.translators.manager import local_fallbacks
from app.translators.ollama import OllamaProvider


# Also the version of the extension that the program puts on the disk.
VERSION = "1.0.3"
router = APIRouter()
PICTURES = TypeAdapter(list[Box])
logger = logging.getLogger(__name__)
# Restoration runs while the same page is translated.
restoration_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="restoration")
# Pages that still tidy up after their result was sent; asyncio keeps only weak references.
streamed_pages: set[asyncio.Task] = set()


def services(request: Request):
    return request.app.state.services


async def require_translation_on(request: Request) -> None:
    if not services(request).preferences.translation_enabled:
        raise TranslationOffError()


# Everything that loads a model, so that "off" is really off for every tab.
USES_MODELS = [Depends(require_pairing_token), Depends(require_translation_on)]


async def ensure_local_provider(request: Request, provider: str) -> None:
    """Start the chosen provider. A fallback is started only when it is needed."""
    await start_local_service(request.app, provider)


async def start_local_service(app, provider: str) -> None:
    if not app.state.services.preferences.translation_enabled:
        raise TranslationOffError()
    manager = getattr(app.state, "local_service_manager", None)
    if manager is None:
        return
    if provider == "ollama":
        await asyncio.to_thread(manager.start_ollama)
    if provider == "libretranslate":
        await asyncio.to_thread(manager.start_libretranslate, 300)


def uses_ollama(provider: str, fallback_enabled: bool) -> bool:
    return provider == "ollama" or (fallback_enabled and "ollama" in local_fallbacks(provider))


def keeps_models_warm(request: Request) -> bool:
    return request.app.state.idle_releaser.delay > 0 and services(request).ocr_manager.can_stay_warm()


async def translation_model_loaded(request: Request) -> bool:
    return await services(request).translators.providers["ollama"].is_loaded()


async def make_room_for_ocr(request: Request, ocr_model: str, model: str = "") -> bool:
    """Free the translation model when OCR would push it out of GPU memory.

    ``model`` is the translation model this page will probably need.

    Returns whether the translation model may load while OCR runs.
    """
    if services(request).jobs.active_count > 1:
        return False
    if not services(request).ocr_manager.uses_gpu:
        return not await translation_model_loaded(request)
    needed = warm_models.OCR_PEAK_MIB
    if not services(request).ocr_manager.is_loaded(ocr_model):
        needed += warm_models.OCR_WEIGHTS_MIB
    free = await warm_models.free_gpu_mib()
    if await translation_model_loaded(request):
        if not warm_models.fits(free, needed - warm_models.OCR_PEAK_MIB + warm_models.OCR_MINIMUM_MIB):
            await services(request).translators.providers["ollama"].unload_model()
        return False
    return warm_models.fits(free, needed + model_mib(request, model or services(request).settings.ollama_model))


def model_mib(request: Request, name: str) -> int:
    known = getattr(services(request).translators.providers["ollama"], "alone", {}).get(name)
    return getattr(known, "mib", None) or warm_models.translation_model_mib(name)


async def make_room_for_translation(request: Request, ocr_model: str, wanted: OllamaProvider | None = None) -> None:
    ocr_manager = services(request).ocr_manager
    if not ocr_manager.uses_gpu:
        return
    await ocr_manager.release_gpu_cache()
    if services(request).jobs.active_count > 1:
        return
    if wanted is not None:
        await services(request).translators.providers["ollama"].keep_only(wanted)
    model = wanted.model_name if wanted is not None else services(request).settings.ollama_model
    needed = 0 if await translation_model_loaded(request) else model_mib(request, model)
    if not warm_models.fits(await warm_models.free_gpu_mib(), needed):
        await ocr_manager.unload(ocr_model)


async def can_restore_on_gpu(request: Request, provider: str, model: str = "") -> bool:
    """Whether the restoration model fits beside the others, one of which may still have to be loaded."""
    if not (services(request).ocr_manager.device or "").startswith("gpu"):
        return False
    needed = GPU_MIB
    if provider == "ollama" and not await translation_model_loaded(request):
        needed += model_mib(request, model or services(request).settings.ollama_model)
    return warm_models.fits(await warm_models.free_gpu_mib(), needed)


async def release_ollama_if_used(request: Request, provider: str | None) -> None:
    if keeps_models_warm(request):
        if (
            provider == "ollama" and services(request).ocr_manager.uses_gpu and not services(request).jobs.active_count
            and not warm_models.fits(await warm_models.free_gpu_mib(), warm_models.OCR_MINIMUM_MIB)
        ):
            # Other programs use the GPU too, so the next page's OCR needs this memory.
            # The restoration model is back in a moment, the translation model takes seconds.
            await asyncio.to_thread(release_graphics_session)
            if not warm_models.fits(await warm_models.free_gpu_mib(), warm_models.OCR_MINIMUM_MIB):
                await services(request).translators.providers["ollama"].unload_model()
        # The next page usually follows within seconds, so keep the OCR weights
        # and the restoration session until a short idle time has passed.
        request.app.state.idle_releaser.touch()
        return
    await asyncio.to_thread(release_shared_session)
    await asyncio.to_thread(release_shared_reader)
    if provider != "ollama" or services(request).jobs.active_count:
        return
    ollama = services(request).translators.providers["ollama"]
    try:
        await ollama.unload_model()
    except Exception:
        # Cleanup must never replace an otherwise successful translation
        # response. The app-owned process-tree cleanup below is the fallback.
        pass
    # Keep only Ollama's lightweight coordinator ready for the next page. The
    # confirmed model unload above removes llama-server and its GPU allocation;
    # the explicit memory-optimization endpoint still stops the whole private
    # process tree when the user asks for maximum RAM cleanup.


async def read_image(file: UploadFile, request: Request) -> tuple[bytes, object]:
    if file.content_type not in {"image/png", "image/jpeg", "image/webp"}:
        raise HTTPException(415, detail={"code": "invalid_mime", "message": "Only PNG, JPEG and WebP"})
    settings = services(request).settings
    data = await file.read(settings.max_image_bytes + 1)
    if len(data) > settings.max_image_bytes:
        raise HTTPException(413, detail={"code": "image_too_large", "message": say("api.imageTooLarge")})
    try:
        return data, load_and_validate_image(data, settings.max_image_pixels)
    except ValueError as exc:
        raise HTTPException(422, detail={"code": "invalid_image", "message": str(exc)}) from exc


@router.get("/health")
async def health(request: Request):
    return {"status": "ok", "service": "web-image-translator", "version": VERSION, "loopbackOnly": services(request).settings.host in {"127.0.0.1", "localhost"}}


@router.get("/v1/providers")
async def provider_statuses(request: Request):
    providers = services(request).translators.providers.values()
    statuses = list(await asyncio.gather(*(provider.health_check() for provider in providers)))
    manager = getattr(request.app.state, "local_service_manager", None)
    if manager is not None:
        for index, status in enumerate(statuses):
            if status.provider_id == "ollama" and status.status == "not_running" and manager.ollama_exe.is_file() and not services(request).translators.providers["ollama"].has_any_model:
                statuses[index] = status.model_copy(update={"status": "missing_model", "message": "No translation model"})
                continue
            installed = (
                status.provider_id == "libretranslate" and manager.libre_exe.is_file()
            ) or (
                status.provider_id == "ollama" and manager.ollama_exe.is_file()
            )
            if installed and status.status == "not_running":
                statuses[index] = status.model_copy(
                    update={"status": "ready", "message": "Starts with the next translation"}
                )
            elif status.provider_id in ("libretranslate", "ollama") and status.status == "not_running":
                statuses[index] = status.model_copy(update={"status": "not_installed", "message": "Not installed"})
    return statuses


@router.get("/v1/providers/{provider_id}/health")
async def provider_health(provider_id: str, request: Request):
    provider = services(request).translators.providers.get(provider_id)
    if not provider:
        raise HTTPException(404, detail={"code": "provider_not_found", "message": "No such translator"})
    return await provider.health_check()


@router.get("/v1/languages")
async def languages():
    return offered()


@router.get("/v1/models/ocr")
async def ocr_models(request: Request):
    return services(request).ocr_manager.list_models()


@router.post("/v1/models/ocr/download", dependencies=USES_MODELS)
async def download_ocr_model(body: dict, request: Request):
    model_id = str(body.get("model_id", ""))
    if model_id not in MODELS:
        raise HTTPException(404, detail={"code": "model_not_found", "message": "No such model"})
    await services(request).ocr_manager.load(model_id)
    return {"modelId": model_id, "status": "installed", "message": "Downloaded and opened"}


@router.delete("/v1/models/ocr/{model_id}", dependencies=[Depends(require_pairing_token)])
async def delete_ocr_model(model_id: str, request: Request):
    manager = services(request).ocr_manager
    await manager.unload(model_id)
    return {"modelId": model_id, "status": "unloaded", "message": "Freed. Its files stay"}


@router.post("/v1/models/ocr/{model_id}/load", dependencies=USES_MODELS)
async def load_ocr_model(model_id: str, request: Request):
    await services(request).ocr_manager.load(model_id)
    return {"modelId": model_id, "status": "loaded"}


@router.post("/v1/models/ocr/{model_id}/unload", dependencies=[Depends(require_pairing_token)])
async def unload_ocr_model(model_id: str, request: Request):
    await services(request).ocr_manager.unload(model_id)
    return {"modelId": model_id, "status": "unloaded"}


@router.get("/v1/ollama/models")
async def ollama_models(request: Request):
    provider = services(request).translators.providers["ollama"]
    try:
        models = await provider._tags()
        return [{"name": m.get("name") or m.get("model"), "size": m.get("size", 0), "selected": (m.get("name") or m.get("model")) == provider.model_name} for m in models]
    except Exception:
        return []


@router.post("/v1/translate/text", response_model=TextTranslationResponse, dependencies=USES_MODELS)
async def translate_text(body: TextTranslationRequest, request: Request):
    try:
        body.items = await asyncio.to_thread(services(request).glossary.enrich, body.items, body.work_context, body.work_id, body.target_language)
    except KeyError as exc:
        raise HTTPException(404, detail={'message': str(exc)}) from exc
    job_id = body.job_id or f"job-{uuid.uuid4().hex}"
    registry = services(request).jobs
    registry.track_current(job_id)
    request.app.state.local_translators.begin(body.provider)
    actual: str | None = None
    ollama_prepared = False
    ollama_used = False
    try:
        fully_cached = await services(request).translators.is_fully_cached(
            body.provider,
            body.items,
            body.source_language,
            body.target_language,
        )
        if not fully_cached:
            await ensure_local_provider(request, body.provider)
            ollama_prepared = body.provider == "ollama"
        actual, results = await services(request).translators.translate(body.provider, body.items, body.source_language, body.target_language, body.fallback_enabled)
        ollama_used = actual == "ollama" and any(not result.cached for result in results)
        return TextTranslationResponse(job_id=job_id, requested_provider=body.provider, actual_provider=actual, results=results)
    finally:
        registry.finish(job_id)
        request.app.state.local_translators.end()
        possible_ollama = uses_ollama(body.provider, body.fallback_enabled)
        release_provider = "ollama" if ollama_used or ollama_prepared else (
            "ollama" if actual is None and possible_ollama else None
        )
        await release_ollama_if_used(request, release_provider)


def parse_options(raw: str | None) -> OCRPreprocessOptions:
    try:
        return OCRPreprocessOptions.model_validate_json(raw) if raw else OCRPreprocessOptions()
    except Exception as exc:
        raise HTTPException(422, detail={"code": "invalid_preprocessing", "message": "Wrong preprocessing"}) from exc


@router.post("/v1/ocr", response_model=OCRResponse, dependencies=USES_MODELS)
async def ocr(request: Request, image: UploadFile = File(...), source_language: str = Form("auto"), model_id: str | None = Form(None), preprocessing: str | None = Form(None)):
    data, loaded_image = await read_image(image, request)
    selected_model = model_id or model_for_language(source_language)
    options = parse_options(preprocessing)
    job_id = f"job-{uuid.uuid4().hex}"
    services(request).jobs.track_current(job_id)
    try:
        regions, _ = await services(request).ocr_detector.detect(data, loaded_image, selected_model, source_language, options)
        return OCRResponse(job_id=job_id, ocr_model=selected_model, source_language=source_language, preprocessing=options, regions=regions, image_width=loaded_image.width, image_height=loaded_image.height)
    finally:
        services(request).jobs.finish(job_id)


@router.post("/v1/translate/image", response_model=ImageTranslationResponse, dependencies=USES_MODELS)
async def translate_image(
    request: Request, image: UploadFile = File(...), source_language: str = Form("auto"), target_language: str = Form("ko"),
    provider: str = Form("ollama"), fallback_enabled: bool = Form(False), cloud_consent: bool = Form(False),
    model_id: str | None = Form(None), preprocessing: str | None = Form(None), job_id: str | None = Form(None),
    work_context: str | None = Form(None), work_id: str | None = Form(None), stream: bool = Form(False),
    reading_direction: ReadingDirection = Form("ltr"), pictures: str | None = Form(None),
    fresh: bool = Form(False), forget_names: bool = Form(False),
):
    """Translate a picture; with ``stream``, balloon by balloon.

    A streamed answer is one JSON object per line: ``{"partial": ...}`` with
    single finished regions, then ``{"result": ...}`` with the complete page,
    which replaces them, or ``{"error": ...}``.

    ``fresh`` uses no stored result of this page, only replaces them.
    ``forget_names`` also ignores names learned from other pages, unless the
    user confirmed them.
    """
    try:
        context = WorkContext.model_validate_json(work_context) if work_context else WorkContext()
        work = await asyncio.to_thread(services(request).glossary.get, work_id) if work_id else await asyncio.to_thread(services(request).glossary.resolve, context)
    except (ValueError, KeyError) as exc:
        raise HTTPException(422, detail={'message': str(exc)}) from exc
    if provider not in get_args(ProviderId):
        raise HTTPException(422, detail={"code": "invalid_provider", "message": "No such translator"})
    if provider in CLOUD_RECIPIENTS and not cloud_consent:
        raise HTTPException(422, detail={"code": "cloud_consent_required", "message": say("api.needsConsent", service=CLOUD_RECIPIENTS[provider])})
    data, loaded_image = await read_image(image, request)
    selected_model = model_id or model_for_language(source_language)
    options = parse_options(preprocessing)
    try:
        picture_boxes = PICTURES.validate_json(pictures) if pictures else []
    except ValidationError as exc:
        raise HTTPException(422, detail={"code": "invalid_pictures", "message": "Wrong places of the pictures"}) from exc
    job_id = job_id or f"job-{uuid.uuid4().hex}"
    if not job_id.startswith("job-") or len(job_id) > 84:
        raise HTTPException(422, detail={"code": "invalid_job_id", "message": "Wrong job ID"})

    def translate(emit):
        def emit_and_tell(value: ImageRegion | ImageTranslationResponse) -> None:
            emit(value)
            if isinstance(value, ImageTranslationResponse) and any(region.translation_success for region in value.regions):
                request.app.state.start_request.page_translated(urlsplit(context.url or "").hostname or "")

        return translate_page(
            request, data, loaded_image, job_id, source_language, target_language, provider, fallback_enabled,
            selected_model, options, context, work, emit_and_tell, reading_direction, picture_boxes, fresh, forget_names,
        )

    if not stream:
        output: list[ImageTranslationResponse] = []
        await translate(lambda value: output.append(value) if isinstance(value, ImageTranslationResponse) else None)
        return output[0]
    return StreamingResponse(stream_page(translate, loaded_image.width, loaded_image.height), media_type="application/x-ndjson")


async def stream_page(translate: Callable, width: int, height: int):
    lines: asyncio.Queue[str | None] = asyncio.Queue()
    answered = False

    def emit(value: ImageRegion | ImageTranslationResponse) -> None:
        nonlocal answered
        if isinstance(value, ImageTranslationResponse):
            answered = True
            lines.put_nowait('{"result":' + value.model_dump_json() + "}\n")
            lines.put_nowait(None)
        else:
            lines.put_nowait(f'{{"partial":{{"image_width":{width},"image_height":{height},"regions":[{value.model_dump_json()}]}}}}\n')

    async def run() -> None:
        try:
            await translate(emit)
        except asyncio.CancelledError:
            failure = {"code": "cancelled", "message": say("api.cancelled")}
        except ServiceError as error:
            failure = {"code": error.code, "message": error.message}
        except HTTPException as error:
            failure = error.detail
        except Exception:
            logger.exception("Could not translate the page")
            failure = {"code": "internal_error", "message": say("api.failed")}
        else:
            return
        if not answered:
            lines.put_nowait(json.dumps({"error": failure}, ensure_ascii=False) + "\n")
            lines.put_nowait(None)

    task = asyncio.create_task(run())
    streamed_pages.add(task)
    task.add_done_callback(streamed_pages.discard)
    try:
        while (line := await lines.get()) is not None:
            yield line
    finally:
        if not answered:
            # The reader left before the end.
            task.cancel()


async def translate_page(
    request: Request, data: bytes, loaded_image, job_id: str, source_language: str, target_language: str,
    provider: str, fallback_enabled: bool, selected_model: str, options: OCRPreprocessOptions,
    context: WorkContext, work: dict | None, emit: Callable[[ImageRegion | ImageTranslationResponse], None],
    reading_direction: ReadingDirection = "ltr", pictures: Sequence[Box] = (),
    fresh: bool = False, forget_names: bool = False,
) -> None:
    """Emit the finished page, preceded by single balloons, then tidy up."""
    # Again: translation may have been turned off while the picture was read.
    await require_translation_on(request)
    services(request).jobs.track_current(job_id)
    request.app.state.local_translators.begin(provider)
    partial = PartialPage(emit)
    actual: str | None = None
    ollama_prepared = False
    ollama_used = False
    ollama_prepare_task: asyncio.Task | None = None
    load_during_ocr = False
    ollama = services(request).translators.providers["ollama"]
    local_model = ollama.expected(source_language, target_language)
    prepare_task: asyncio.Task | None = None
    try:
        if hasattr(services(request).translators.providers[provider], "prepare"):
            async def start_program_while_ocr_runs() -> None:
                # A repeated page needs neither OCR nor the program.
                await asyncio.sleep(0.3)
                try:
                    await services(request).translators.providers[provider].prepare()
                except ServiceError:
                    pass  # The translation request reports what is wrong.

            prepare_task = asyncio.create_task(start_program_while_ocr_runs())
        local_manager = getattr(request.app.state, "local_service_manager", None)
        if provider == "ollama" and local_manager is not None:
            ollama_prepared = True

            async def start_ollama_while_ocr_runs() -> None:
                # A cache hit returns almost immediately. The short delay lets
                # the route cancel this task before spawning Ollama in that
                # case, while remaining negligible beside a cold GPU OCR pass.
                await asyncio.sleep(0.05)
                await ensure_local_provider(request, provider)
                if load_during_ocr:
                    # Reading the model from disk dominates a cold start, so
                    # overlap it with OCR when both fit on the GPU.
                    await local_model.prepare_model()

            # Do not wait for the Ollama process' cold start before beginning
            # OCR. On smaller GPUs only the server startup overlaps, because
            # loading both neural models at once makes each slower.
            load_during_ocr = keeps_models_warm(request) and await make_room_for_ocr(request, selected_model, local_model.model_name)
            ollama_prepare_task = asyncio.create_task(start_ollama_while_ocr_runs())
        sounds = services(request).preferences.reading["soundEffects"] is True
        ocr_task = asyncio.create_task(
            services(request).ocr_detector.detect(data, loaded_image, selected_model, source_language, options, fresh=fresh, sounds=sounds)
        )
        try:
            regions, _ = await asyncio.shield(ocr_task)
        except asyncio.CancelledError:
            # A page turn cancels the job, but the GPU thread cannot be
            # interrupted. Let it end before the next page uses the engine.
            await asyncio.wait({ocr_task})
            raise
        # Not part of the OCR cache, so changing these needs no new OCR.
        regions = without_illegible(regions)
        regions = await asyncio.to_thread(
            without_background, regions, loaded_image, str(services(request).preferences.reading["backgroundText"]))
        if not sounds:
            regions = await asyncio.to_thread(without_sounds, regions, loaded_image)
        regions = await asyncio.to_thread(without_abbreviations, regions, loaded_image)
        regions = await asyncio.to_thread(in_reading_order, regions, loaded_image, reading_direction, pictures)
        if regions:
            local_model = ollama.for_page([region.source_text for region in regions], source_language, target_language)
        # OCR and the translation model share an 8GB GPU. Keeping Paddle's model and
        # allocator cache resident makes Ollama offload layers to the CPU and
        # cuts translation throughput by roughly 3-4x. OCR regions are plain
        # data now, so release the GPU model before translation begins.
        ocr_manager = services(request).ocr_manager
        if keeps_models_warm(request):
            if ocr_manager.is_loaded(selected_model):
                if load_during_ocr and ollama_prepare_task is not None and regions:
                    # Judge free memory once the overlapping load has finished.
                    await asyncio.wait({ollama_prepare_task})
                if provider == "ollama":
                    await make_room_for_translation(request, selected_model, local_model)
        elif ocr_manager.device and ocr_manager.device.startswith("gpu"):
            await ocr_manager.unload(selected_model)
        texts = [region.source_text for region in regions]
        items = [TranslationItem(id=region.id, text=text, readings=readings) for region, text, readings in zip(regions, texts, readings_for(texts, regions))]
        page = hashlib.sha256(data).hexdigest()[:16]
        if source_language in {"ja", "auto"}:
            work = await asyncio.to_thread(
                services(request).glossary.learn, context, work['id'] if work else None, regions, page)
        items = await asyncio.to_thread(services(request).glossary.enrich, items, context, work['id'] if work else None, target_language,
                                        page if forget_names else '')
        actual = provider
        results = []
        redraw = bool(services(request).preferences.reading["restoreBackground"])
        restore = partial_function(prepare_image_regions, redraw=redraw)
        on_text = None
        if items:
            use_graphics_card(await can_restore_on_gpu(request, provider, local_model.model_name))
            fully_cached = not fresh and await services(request).translators.is_fully_cached(
                provider,
                items,
                source_language,
                target_language,
            )
            if not fully_cached:
                if redraw and keeps_models_warm(request):
                    # After OCR, so that it does not slow down a cold OCR start.
                    restoration_pool.submit(preload_shared_session)
                expected = expected_translations(regions)
                early = restoration_pool.submit(
                    prepare_image_regions, loaded_image, regions, expected, partial.restored, redraw=redraw)
                on_text = partial.translated

                def restore(image, final_regions, translations):
                    try:
                        prepared = early.result()
                    except Exception:
                        return prepare_image_regions(image, final_regions, translations, redraw=redraw)
                    return finish_restoration(image, prepared, final_regions, expected, translations, redraw)

                if ollama_prepare_task is not None:
                    try:
                        await ollama_prepare_task
                    except ServiceError:
                        # The normal translation request below returns the
                        # provider's actionable error or succeeds after a
                        # transient preparation failure.
                        pass
                else:
                    await ensure_local_provider(request, provider)
                    ollama_prepared = provider == "ollama"
            # Only English leaves open how people talk to each other.
            told = f"{work['id'] if work else automatic_key(context)}|{target_language}" if is_latin_page(regions) else ''
            earlier = services(request).earlier_lines.before(told, page)
            actual, results = await services(request).translators.translate(
                provider, items, source_language, target_language, fallback_enabled, on_text, fresh=fresh,
                **({'earlier': earlier} if earlier else {}))
            if told:
                services(request).earlier_lines.remember(told, page, results)
            ollama_used = actual == "ollama" and any(not result.cached for result in results)
        output = await prepare_cached(services(request).cache, loaded_image, regions, results,
                                      [item.glossary_scope for item in items], restore, fresh, redraw)
        emit(ImageTranslationResponse(job_id=job_id, requested_provider=provider, actual_provider=actual, ocr_model=selected_model, source_language=source_language, target_language=target_language, regions=output, image_width=loaded_image.width, image_height=loaded_image.height))
    finally:
        partial.close()
        if prepare_task is not None:
            prepare_task.cancel()
        if ollama_prepare_task is not None:
            if not ollama_prepare_task.done():
                ollama_prepare_task.cancel()
            try:
                await ollama_prepare_task
            except (asyncio.CancelledError, Exception):
                pass
        services(request).jobs.finish(job_id)
        request.app.state.local_translators.end()
        possible_ollama = uses_ollama(provider, fallback_enabled)
        release_provider = "ollama" if ollama_used or ollama_prepared else (
            "ollama" if actual is None and possible_ollama else None
        )
        await release_ollama_if_used(request, release_provider)


@router.post("/v1/jobs/{job_id}/cancel", dependencies=[Depends(require_pairing_token)])
async def cancel_job(job_id: str, request: Request):
    return {"jobId": job_id, "cancelled": services(request).jobs.cancel(job_id)}


@router.post("/v1/settings/memory", dependencies=[Depends(require_pairing_token)])
async def set_memory_mode(body: dict, request: Request):
    mode = str(body.get("mode", "auto"))
    custom_limit = body.get("custom_limit")
    if mode not in {"auto", "low", "balanced", "fast", "custom"}:
        raise HTTPException(422, detail={"code": "invalid_memory_mode", "message": "No such mode"})
    if custom_limit is not None and (not isinstance(custom_limit, int) or not 1 <= custom_limit <= 8):
        raise HTTPException(422, detail={"code": "invalid_model_limit", "message": "The limit has to be from 1 to 8"})
    services(request).ocr_manager.configure_mode(mode, custom_limit)
    return {"mode": mode, "maxLoadedModels": services(request).ocr_manager.max_loaded}


@router.get("/v1/memory/status", dependencies=[Depends(require_pairing_token)])
async def memory_status(request: Request):
    ollama = services(request).translators.providers["ollama"]
    try:
        running = await ollama.running_models()
    except Exception:
        running = []
    return {
        "activeJobs": services(request).jobs.active_count,
        "ollamaModels": [
            {
                "name": model.get("name") or model.get("model"),
                "ramBytes": max(0, int(model.get("size") or 0) - int(model.get("size_vram") or 0)),
                "vramBytes": int(model.get("size_vram") or 0),
                "contextLength": int(model.get("context_length") or 0),
            }
            for model in running
        ],
        "ocrModels": [model.id for model in services(request).ocr_manager.list_models() if model.loaded],
        "libreTranslateRunning": any(
            status.status == "ready"
            for status in [await services(request).translators.providers["libretranslate"].health_check()]
        ),
    }


@router.post("/v1/memory/optimize", dependencies=[Depends(require_pairing_token)])
async def optimize_memory(request: Request, keep_ollama_ready: bool = False):
    registry = services(request).jobs
    if keep_ollama_ready and (keeps_models_warm(request) or not services(request).preferences.idle_release_enabled):
        # Automatic cleanup after every translation: wait for a pause instead
        # of unloading models the next page needs. The button frees them now.
        request.app.state.idle_releaser.touch()
        return {
            "status": "scheduled", "ollamaUnloaded": False, "ollamaProcessStopped": False,
            "ocrModelsUnloaded": 0, "libreTranslateStopped": False, "freedRamBytes": 0, "freedVramBytes": 0,
            "message": f"The models are freed after {request.app.state.idle_releaser.delay:.0f} seconds without a page",
        }
    if registry.active_count:
        raise HTTPException(
            409,
            detail={"code": "jobs_active", "message": "A page is being translated"},
        )
    return await release_models(request, keep_ollama_ready)


async def release_models(request: Request, keep_ollama_ready: bool = False) -> dict:
    """Free every local model now and report how much memory they held."""
    request.app.state.idle_releaser.cancel()
    request.app.state.local_translators.stand_in.cancel()
    await asyncio.to_thread(release_shared_session)
    await asyncio.to_thread(release_shared_reader)
    ollama = services(request).translators.providers["ollama"]
    try:
        before_models = await ollama.running_models()
    except Exception:
        before_models = []
    configured_loaded = any(ollama._is_configured_model(model) for model in before_models)
    ollama_unloaded = await ollama.unload_model() if configured_loaded else True
    ocr_unloaded = await services(request).ocr_manager.unload_all()
    manager = getattr(request.app.state, "local_service_manager", None)
    ollama_stopped = (
        await asyncio.to_thread(manager.stop_ollama)
        if manager is not None and not keep_ollama_ready
        else False
    )
    libre_stopped = await asyncio.to_thread(manager.stop_libretranslate) if manager is not None else False
    try:
        # Asking a program that has ended takes two seconds.
        after_models = await ollama.running_models() if before_models and not ollama_stopped else []
    except Exception:
        after_models = []
    before_ram = sum(
        max(0, int(model.get("size") or 0) - int(model.get("size_vram") or 0))
        for model in before_models
    )
    after_ram = sum(
        max(0, int(model.get("size") or 0) - int(model.get("size_vram") or 0))
        for model in after_models
    )
    before_vram = sum(int(model.get("size_vram") or 0) for model in before_models)
    after_vram = sum(int(model.get("size_vram") or 0) for model in after_models)
    freed_ram = max(
        0,
        before_ram - after_ram,
    )
    freed_vram = max(
        0,
        before_vram - after_vram,
    )
    return {
        "status": "optimized",
        "ollamaUnloaded": ollama_unloaded,
        "ollamaProcessStopped": ollama_stopped,
        "ocrModelsUnloaded": ocr_unloaded,
        "libreTranslateStopped": libre_stopped,
        "freedRamBytes": freed_ram,
        "freedVramBytes": freed_vram,
        "message": "Freed the local models",
    }


@router.get("/v1/settings/translation", dependencies=[Depends(require_pairing_token)])
async def get_translation_state(request: Request):
    return {"enabled": services(request).preferences.translation_enabled, "namesChangedAt": services(request).glossary.changed_at}


@router.post("/v1/settings/translation", dependencies=[Depends(require_pairing_token)])
async def set_translation_state(body: dict, request: Request, background: BackgroundTasks):
    """Turn translation on, or off: stop running pages, free all models and refuse new pages."""
    enabled = body.get("enabled")
    if not isinstance(enabled, bool):
        raise HTTPException(422, detail={"code": "invalid_translation_state", "message": "enabled has to be true or false"})
    state = request.app.state
    async with state.translation_switch:
        # First, so that no tab can start a page while the models are leaving.
        await services(request).preferences.set_translation_enabled(enabled)
        if enabled:
            return {"enabled": True, "cancelled": 0, "message": say("api.turnedOn")}
        cancelled = await services(request).jobs.cancel_all(timeout=30)
        try:
            await release_models(request)
        except Exception:
            # Translation is off either way, and the restart below frees the rest.
            logger.exception("Could not free every model")
    # Only the end of the process returns what the GPU libraries hold (2 GB).
    if state.restart_app is not None:
        background.add_task(state.restart_app)
    return {"enabled": False, "cancelled": cancelled, "message": say("api.turnedOff")}


def reading_answer(request: Request) -> dict:
    preferences = services(request).preferences
    return {
        "settings": preferences.reading, "imported": preferences.reading_imported,
        "translationEnabled": preferences.translation_enabled, "version": VERSION,
        "letters": services(request).fonts.letters(preferences.reading), "interfaceLanguage": language(),
    }


@router.get("/v1/settings/reading", dependencies=[Depends(require_pairing_token)])
async def get_reading_settings(request: Request):
    return reading_answer(request)


@router.post("/v1/settings/reading", dependencies=[Depends(require_pairing_token)])
async def set_reading_settings(body: dict, request: Request):
    wrong = [name for name, value in body.items() if not reading_settings.is_valid(name, value)]
    if wrong:
        raise HTTPException(422, detail={"code": "invalid_reading_setting", "message": f"Wrong values: {', '.join(wrong)}"})
    if reading_settings.lacks_consent({**services(request).preferences.reading, **body}):
        raise HTTPException(422, detail={"code": "cloud_consent_required", "message": "The user has not agreed to this service"})
    before = services(request).preferences.reading["provider"]
    await services(request).preferences.set_reading(body)
    if services(request).preferences.reading["provider"] != before:
        request.app.state.local_translators.choice_changed()
    if not services(request).preferences.reading["restoreBackground"]:
        await asyncio.to_thread(release_shared_session)
    return reading_answer(request)


@router.post("/v1/settings/reading/import", dependencies=[Depends(require_pairing_token)])
async def import_reading_settings(body: dict, request: Request):
    """The settings that an extension before 0.3.14 kept in Chrome. Later calls change nothing."""
    await services(request).preferences.import_reading(reading_settings.only_valid(body))
    return reading_answer(request)


@router.get("/v1/settings/updates", dependencies=[Depends(require_pairing_token)])
async def get_update_settings(request: Request):
    return services(request).preferences.public_status()


@router.post("/v1/settings/updates", dependencies=[Depends(require_pairing_token)])
async def set_update_settings(body: dict, request: Request):
    enabled = body.get("auto_update_enabled")
    if not isinstance(enabled, bool):
        raise HTTPException(422, detail={"code": "invalid_auto_update_setting", "message": "auto_update_enabled has to be true or false"})
    await services(request).preferences.set_auto_update_enabled(enabled)
    services(request).ocr_manager.configure_auto_updates(enabled)
    return services(request).preferences.public_status()


@router.delete("/v1/cache", dependencies=[Depends(require_pairing_token)])
async def clear_cache(request: Request):
    await services(request).cache.clear()
    return {"status": "cleared"}
