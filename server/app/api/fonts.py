"""Fonts: the window manages them, Chrome only fetches the chosen one."""
from __future__ import annotations

import asyncio
import base64
import binascii

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse

from app.core.fonts import FontProblem
from app.core.security import require_pairing_token

router = APIRouter(dependencies=[Depends(require_pairing_token)])


async def _change(action, *values):
    try:
        return await asyncio.to_thread(action, *values)
    except FontProblem as exc:
        raise HTTPException(422, detail={"code": exc.code, "message": str(exc)}) from exc


@router.get("/v1/fonts/{key}")
async def font_file(key: str, request: Request):
    path = await asyncio.to_thread(request.app.state.services.fonts.file, key)
    if path is None:
        raise HTTPException(404, detail={"code": "no_font", "message": "No such font file"})
    return FileResponse(path, media_type="application/octet-stream")


@router.get("/v1/desktop/fonts")
async def fonts(request: Request):
    return await asyncio.to_thread(request.app.state.services.fonts.list)


@router.post("/v1/desktop/fonts/get/{name}")
async def get_font(name: str, request: Request):
    return await _change(request.app.state.services.fonts.get, name)


@router.post("/v1/desktop/fonts")
async def add_font(body: dict, request: Request):
    store = request.app.state.services.fonts
    if "installed" in body:
        return await _change(store.add_installed, str(body["installed"]))
    try:
        data = base64.b64decode(str(body.get("data", "")), validate=True)
    except binascii.Error:
        data = b""
    return await _change(store.add_file, data)


@router.delete("/v1/desktop/fonts/{name}")
async def remove_font(name: str, request: Request):
    services = request.app.state.services
    if services.preferences.reading["font"] == name:
        await services.preferences.set_reading({"font": ""})
    await _change(services.fonts.remove, name)
    return {"removed": True}
