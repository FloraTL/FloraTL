from __future__ import annotations

import hmac
import time

from fastapi import Header, HTTPException, Request

from app.core.interface import say


async def require_pairing_token(request: Request, x_pairing_token: str = Header(default="")) -> None:
    expected = request.app.state.services.settings.get_or_create_pairing_token()
    from_app = "x-desktop-app" in request.headers
    if not x_pairing_token or not hmac.compare_digest(x_pairing_token, expected):
        # Any web page can ask without a code. That says nothing about the extension.
        if x_pairing_token and not from_app:
            request.app.state.extension_refused_at = time.time()
        raise HTTPException(status_code=401, detail={"code": "invalid_pairing_token", "message": say("api.wrongCode")})
    if not from_app:
        # The desktop window shows whether Chrome has reached this server.
        request.app.state.extension_seen_at = time.time()
