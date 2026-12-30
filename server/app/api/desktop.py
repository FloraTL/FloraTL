"""What the desktop window shows and changes, besides the routes it shares with the extension."""
from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request

from app.api import routes
from app.core import languages
from app.core.chatgpt_login import ChatGPTLogin
from app.core.interface import say
from app.core.preferences import IDLE_CHOICES
from app.core.security import require_pairing_token

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/desktop", dependencies=[Depends(require_pairing_token)])


def chatgpt(request: Request) -> ChatGPTLogin:
    return request.app.state.services.translators.providers["chatgpt"].login


@router.get("/state")
async def state(request: Request):
    services = request.app.state.services
    return {
        "translationEnabled": services.preferences.translation_enabled,
        "wantedScreen": request.app.state.wanted_screen,
        "activeJobs": services.jobs.active_count,
        "modelsHeld": request.app.state.holds_models(),
        "start": request.app.state.start_request.status(),
        "autoUpdateEnabled": services.preferences.auto_update_enabled,
        "idleReleaseEnabled": services.preferences.idle_release_enabled,
        "idleReleaseSeconds": request.app.state.idle_releaser.delay,
        "reading": services.preferences.reading,
        "readingImported": services.preferences.reading_imported,
        "languages": languages.offered(),
        "logins": {
            "chatgpt": chatgpt(request).status(),
            **{service: {"waiting": sign_in.waiting} for service, sign_in in services.sign_ins.items()},
        },
        "extensionSeenAt": request.app.state.extension_seen_at,
        "extensionRefusedAt": request.app.state.extension_refused_at,
    }


@router.get("/works")
async def recent_works(request: Request, limit: int = 3):
    services = request.app.state.services
    return await asyncio.to_thread(services.glossary.recent, max(1, min(limit, 5000)), services.preferences.reading["targetLanguage"])


@router.post("/open")
async def open_window(body: dict, request: Request):
    """Chrome's button for what the window does: show the window with that screen."""
    show = request.app.state.show_window
    if show is None:
        raise HTTPException(409, detail={"code": "no_window", "message": say("api.noWindow")})
    request.app.state.wanted_screen = {"name": str(body.get("screen", "home")), "work": str(body.get("work", "")), "number": request.app.state.wanted_screen["number"] + 1}
    await asyncio.to_thread(show)
    return {"opened": True}


@router.post("/start")
async def start_translating(request: Request):
    """The window's button: translate the page that Chrome shows."""
    if not request.app.state.services.preferences.translation_enabled:
        raise HTTPException(409, detail={"code": "translation_off", "message": say("api.isOff")})
    return {"number": request.app.state.start_request.ask()}


@router.get("/start/wait")
async def wait_for_start(request: Request):
    """Chrome asks this over and over. ``number`` is null when nobody pressed the button."""
    state = request.app.state
    return {"number": await state.start_request.wait(request.is_disconnected, lambda: state.is_stopping())}


@router.post("/start/{number}")
async def report_start(number: int, body: dict, request: Request):
    request.app.state.start_request.report(number, *(str(body.get(name, ""))[:300] for name in ("phase", "site", "message")))
    return {"ok": True}


@router.post("/token")
async def new_token(request: Request):
    """Issue a new pairing token. The extension finds it in its folder when the old one is refused."""
    token = await asyncio.to_thread(request.app.state.services.settings.rotate_pairing_token)
    if request.app.state.share_code is not None:
        await asyncio.to_thread(request.app.state.share_code, token)
    request.app.state.extension_seen_at = request.app.state.extension_refused_at = 0.0
    return {"renewed": True}


@router.post("/idle-release")
async def set_idle_release(body: dict, request: Request):
    enabled, seconds = body.get("enabled"), body.get("seconds")
    if not isinstance(enabled, bool) or seconds is not None and seconds not in IDLE_CHOICES:
        raise HTTPException(422, detail={"code": "invalid_idle_release", "message": "Not one of the offered times"})
    await request.app.state.services.preferences.set_idle_release(enabled, seconds)
    if seconds is not None:
        request.app.state.idle_releaser.delay = seconds
    # Models that are loaded already start, or stop, waiting to be freed.
    if enabled:
        request.app.state.idle_releaser.touch()
    else:
        request.app.state.idle_releaser.cancel()
    return {"enabled": enabled, "seconds": request.app.state.idle_releaser.delay}


@router.post("/free-models")
async def free_models(request: Request, background: BackgroundTasks):
    """Free all local models now. Translation stays on, and the next page loads them again."""
    state = request.app.state
    async with state.translation_switch:
        if state.services.jobs.active_count or state.local_translators.busy:
            raise HTTPException(409, detail={"code": "jobs_active", "message": "A page is being translated"})
        try:
            await routes.release_models(request)
        except Exception:
            # The restart below frees the rest, and "modelsHeld" tells whether it did.
            logger.exception("Could not free every model")
    if state.restart_app is not None:
        background.add_task(state.restart_app, while_on=True)
    return {"freed": True}


# Signing in to translation services. No answer holds a token.
@router.post("/logins/chatgpt")
async def sign_in_to_chatgpt(body: dict, request: Request):
    """OpenAI's page, for the window to open. ``state`` tells when the user is done.

    A browser that this process started would end together with the engine.
    """
    return {"address": await chatgpt(request).start(other_account=body.get("otherAccount") is True)}


@router.post("/logins/chatgpt/welcomed")
async def welcomed_to_chatgpt(request: Request):
    await asyncio.to_thread(chatgpt(request).welcomed)
    return chatgpt(request).status()


@router.delete("/logins/chatgpt")
async def sign_out_of_chatgpt(request: Request):
    return {"confirmed": await chatgpt(request).sign_out()}


@router.get("/logins/{service}/models")
async def models(service: str, request: Request):
    """What the user's account offers now, each model with the efforts it knows."""
    if service != "chatgpt" and service not in request.app.state.services.sign_ins:
        raise HTTPException(404, detail={"code": "unknown_service", "message": "No such service"})
    return await request.app.state.services.translators.providers[service].models()


@router.post("/logins/{service}")
async def sign_in_to_program(service: str, request: Request):
    sign_in = request.app.state.services.sign_ins.get(service)
    if sign_in is None:
        raise HTTPException(404, detail={"code": "unknown_service", "message": "No such service"})
    await asyncio.to_thread(sign_in.start)
    return {"waiting": True}


@router.post("/logins/{service}/cancel")
async def cancel_sign_in(service: str, request: Request):
    if service == "chatgpt":
        await chatgpt(request).cancel()
    elif service in request.app.state.services.sign_ins:
        request.app.state.services.sign_ins[service].cancel()
    else:
        raise HTTPException(404, detail={"code": "unknown_service", "message": "No such service"})
    return {"waiting": False}
