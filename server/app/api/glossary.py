import asyncio
from typing import Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from app.core.glossary import KOREAN, WorkContext, NameEntry
from app.core.interface import say
from app.core.reading_settings import lacks_consent
from app.core.security import require_pairing_token
from app.ocr.model_registry import model_for_language
from app.translators.prompted import PromptedProvider

router = APIRouter(prefix='/v1/glossary', dependencies=[Depends(require_pairing_token)])
# An extension or a window from before 0.7.2 does not say which language it means.
Language = Literal['ko', 'en', 'ja', 'zh', 'zh-TW']


class WorkCreate(BaseModel):
    title: str = Field(min_length=1, max_length=300)


class WorkChange(BaseModel):
    title: str = Field(default='', max_length=300)
    entries: list[NameEntry] = Field(default_factory=list, max_length=5000)
    disconnect: str = Field(default='', max_length=2500)
    # The one the spellings of the entries are in.
    language: Language = KOREAN


class MergeRequest(BaseModel):
    into: str
    # For names that were confirmed with different spellings in the two works.
    spellings: dict[str, str] = Field(default_factory=dict, max_length=5000)
    language: Language = KOREAN


class SuggestRequest(BaseModel):
    sources: list[str] = Field(min_length=1, max_length=10)
    # Opening a popup must not fill the GPU by itself.
    load_model: bool = False


def store(request):
    return request.app.state.services.glossary


def call(fn, *args):
    try:
        return fn(*args)
    except KeyError as exc:
        raise HTTPException(404, detail={'message': str(exc)}) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, detail={'message': str(exc)}) from exc


@router.get('/works')
def works(request: Request):
    return store(request).list()


@router.post('/works')
def create(body: WorkCreate, request: Request):
    return store(request).create(body.title)


@router.post('/resolve')
def resolve(body: WorkContext, request: Request):
    return store(request).resolve(body)


@router.post('/candidates')
def candidates(body: WorkContext, request: Request, language: Language = KOREAN):
    """Names found on this page's work that the user has not decided on."""
    return store(request).candidates(body, language)


@router.post('/works/{work_id}/suggest')
async def suggest(work_id: str, body: SuggestRequest, request: Request):
    """Ask for spellings of names without a reading, in the way pages are translated."""
    from app.api import routes

    preferences = request.app.state.services.preferences
    subscription = request.app.state.services.translators.providers.get(preferences.reading['provider'])
    if isinstance(subscription, PromptedProvider) and not lacks_consent(preferences.reading):
        # Every question counts towards the user's limit.
        if not body.load_model:
            return {'model_loaded': False, 'suggestions': {}}
        await routes.require_translation_on(request)
        proposals = await subscription.propose_names(body.sources)
        await asyncio.to_thread(store(request).suggest, work_id, proposals)
        return {'model_loaded': True, 'suggestions': proposals}
    provider = request.app.state.services.translators.providers['ollama'].expected('ja', 'ko')
    local_translators = request.app.state.local_translators
    loaded = await routes.translation_model_loaded(request)
    if not loaded and not body.load_model:
        return {'model_loaded': False, 'suggestions': {}}
    local_translators.begin('ollama')
    try:
        if not loaded:
            await routes.require_translation_on(request)
            await routes.ensure_local_provider(request, 'ollama')
            await routes.make_room_for_translation(request, model_for_language('ja'), provider)
        proposals = {source: await provider.propose_name(source) for source in body.sources}
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(503, detail={'code': 'unavailable', 'message': say('api.modelSilent')}) from exc
    finally:
        local_translators.end()
        request.app.state.idle_releaser.touch()
    await asyncio.to_thread(store(request).suggest, work_id, proposals)
    return {'model_loaded': True, 'suggestions': proposals}


@router.get('/export')
def export(request: Request, work_id: str | None = None):
    return call(store(request).export, work_id)


@router.post('/import')
def import_data(body: dict, request: Request):
    return call(store(request).import_data, body)


@router.get('/works/{work_id}')
def get(work_id: str, request: Request):
    return call(store(request).get, work_id)


@router.get('/works/{work_id}/names')
def names(work_id: str, request: Request, language: Language = KOREAN):
    return call(store(request).names, work_id, language)


@router.post('/works/{work_id}/change')
def change(work_id: str, body: WorkChange, request: Request):
    call(store(request).change, work_id, body.title.strip(), body.entries, body.disconnect, body.language)
    return {'ok': True}


@router.post('/works/{work_id}/merge')
def merge(work_id: str, body: MergeRequest, request: Request):
    call(store(request).merge, work_id, body.into, body.spellings, body.language)
    return {'ok': True}


@router.post('/works/{work_id}/different')
def different(work_id: str, request: Request):
    call(store(request).tell_apart, work_id)
    return {'ok': True}


@router.delete('/works/{work_id}')
def delete(work_id: str, request: Request):
    call(store(request).remove, work_id)
    return {'ok': True}


@router.delete('/works')
def delete_all(request: Request):
    call(store(request).remove_all)
    return {'ok': True}


@router.post('/undo')
def undo(request: Request):
    call(store(request).undo)
    return {'ok': True}


@router.post('/works/{work_id}/bind')
def bind(work_id: str, body: WorkContext, request: Request):
    return call(store(request).bind, work_id, body)


@router.post('/works/{work_id}/entries')
def save(work_id: str, body: NameEntry, request: Request, language: Language = KOREAN):
    return call(store(request).save, work_id, body, language)
