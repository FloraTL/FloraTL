"""Sign in with ChatGPT, for using the plan the user already pays for.

This follows OpenAI's published description for apps on the user's own PC
(https://developers.openai.com/siwc/token-sharing-open-source). There is no
client secret: the first sign-in registers this installation and returns the
client ID that every later one uses.

Codes, tokens and addresses that hold them are never logged.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import logging
import secrets
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from functools import cache
from urllib.parse import parse_qsl, urlencode, urlsplit

import httpx
from Crypto.Hash import SHA256
from Crypto.PublicKey import RSA
from Crypto.Signature import pkcs1_15

from app.core.errors import ProviderError
from app.core.secret_store import SecretStore

logger = logging.getLogger(__name__)

APP_NAME = "FloraTL"
NAME = "chatgpt"
CALLBACK = "/auth/callback"
FIRST_PORT = 1455
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPES = f"openid profile email offline_access resource.invoke {PLAN_SCOPE}"
RENEW_BEFORE = 300
CLOCK_DIFFERENCE = 5
# The refresh token cannot be used any more; only a new sign-in helps.
ENDED = {"invalid_grant", "invalid_refresh_token", "token_expired", "refresh_token_expired", "refresh_token_invalidated", "refresh_token_reused"}
TOKENS = ("accessToken", "refreshToken", "expiresAt", "scopes")
PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>FloraTL</title>
<body style="font:18px/1.7 sans-serif;margin:15vh auto;max-width:32em;padding:0 1em"><p>{text}</p>"""


@dataclass(frozen=True)
class OpenAI:
    """The addresses of https://auth.openai.com/.well-known/openid-configuration."""
    issuer: str = "https://auth.openai.com"
    accounts: str = "https://auth.openai.com/api/accounts"
    keys: str = "https://auth.openai.com/.well-known/jwks.json"
    api: str = "https://api.openai.com/v1"


class SignInError(Exception):
    """Why a sign-in did not finish, as a code that the window explains."""


class Refused(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass
class Attempt:
    client_id: str
    subject: str
    state: str
    nonce: str
    verifier: str
    answer: asyncio.Future[dict[str, str]]
    redirect: str = ""


# Reading the certificates takes longer than a request, so it is done once.
_certificates = cache(httpx.create_ssl_context)


def web_client(timeout: float | httpx.Timeout) -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=timeout, verify=_certificates())


def _decoded(part: str) -> bytes:
    return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))


def _random() -> str:
    return secrets.token_urlsafe(48)


def verified_claims(token: str, keys: list[dict], issuer: str, client_id: str, nonce: str) -> dict:
    """What an ID token says, after checking who signed it and for whom."""
    try:
        head, body, signature = token.split(".")
        header, claims = json.loads(_decoded(head)), json.loads(_decoded(body))
        if header["alg"] != "RS256":
            raise ValueError("algorithm")
        key = next(key for key in keys if key["kid"] == header["kid"] and key["kty"] == "RSA")
        public = RSA.construct((int.from_bytes(_decoded(key["n"])), int.from_bytes(_decoded(key["e"]))))
        pkcs1_15.new(public).verify(SHA256.new(f"{head}.{body}".encode()), _decoded(signature))
        audience = claims["aud"] if isinstance(claims["aud"], list) else [claims["aud"]]
        if (claims["iss"] != issuer or client_id not in audience or claims["exp"] < time.time() - CLOCK_DIFFERENCE
                or not secrets.compare_digest(str(claims["nonce"]), nonce) or not str(claims["sub"])):
            raise ValueError("claims")
        return claims
    except (ValueError, KeyError, TypeError, AttributeError, StopIteration, binascii.Error) as exc:
        raise SignInError("not_verified") from exc


class ChatGPTLogin:
    def __init__(self, store: SecretStore, openai: OpenAI = OpenAI(), patience: float = 300, port: int = FIRST_PORT) -> None:
        self._store = store
        self.openai = openai
        self._patience = patience
        self._port = port
        self._attempt: asyncio.Task | None = None
        self._renewal: asyncio.Task | None = None
        self._starting = asyncio.Lock()
        self._leaving = False
        self.problem = ""
        # Called after a sign-in that may use the plan.
        self.when_signed_in: Callable[[], Awaitable[None]] | None = None

    # What the window shows. It never receives a token.
    @property
    def _record(self) -> dict:
        return self._store.read(NAME)

    @property
    def waiting(self) -> bool:
        return self._attempt is not None and not self._attempt.done()

    @property
    def signed_in(self) -> bool:
        return not self._leaving and bool(self._record.get("accessToken"))

    @property
    def may_use_plan(self) -> bool:
        return self.signed_in and PLAN_SCOPE in self._record.get("scopes", [])

    def status(self) -> dict[str, object]:
        record = self._record
        return {"waiting": self.waiting, "problem": self.problem, "signedIn": self.signed_in, "plan": self.may_use_plan,
                "account": record.get("email", ""), "welcome": self.may_use_plan and not record.get("welcomed")}

    def welcomed(self) -> None:
        self._store.write(NAME, {**self._record, "welcomed": True})

    # Signing in
    async def start(self, other_account: bool = False) -> str:
        """The page to open in the browser; empty while an earlier one is still open."""
        async with self._starting:
            return "" if self.waiting else await self._start(other_account)

    async def _start(self, other_account: bool) -> str:
        self.problem = ""
        record = self._record
        if not record.get("hostId"):
            # It identifies this installation and has to exist before the first sign-in.
            record = {**record, "hostId": f"urn:uuid:{uuid.uuid4()}"}
            await asyncio.to_thread(self._store.write, NAME, record)
        known = {} if other_account else record
        attempt = Attempt(known.get("clientId") or record.get("issuedId", ""), known.get("subject", ""), _random(), _random(), _random(), asyncio.get_running_loop().create_future())
        listener = await self._listen(attempt)
        attempt.redirect = f"http://127.0.0.1:{listener.sockets[0].getsockname()[1]}{CALLBACK}"
        self._attempt = asyncio.create_task(self._follow(attempt))
        # Not at the end of the task: cancelling it at once would skip that.
        self._attempt.add_done_callback(lambda _: listener.close())
        values = {
            "client_id": attempt.client_id or "dynamic_agent_client", "ext_agent_host_id": record["hostId"], "response_type": "code",
            "redirect_uri": attempt.redirect, "scope": SCOPES, "resource": self.openai.api, "state": attempt.state, "nonce": attempt.nonce,
            "code_challenge_method": "S256",
            "code_challenge": base64.urlsafe_b64encode(hashlib.sha256(attempt.verifier.encode()).digest()).rstrip(b"=").decode(),
        }
        if not attempt.client_id:
            values["agent_name_hint"] = APP_NAME
        elif known.get("email"):
            values["login_hint"] = known["email"]
        if self.signed_in and not self.may_use_plan:
            # The user declined it before and now asks for it.
            values["prompt"] = "consent"
        return f"{self.openai.accounts}/authorize?{urlencode(values)}"

    async def cancel(self) -> None:
        if self.waiting:
            self._attempt.cancel()
            with suppress(asyncio.CancelledError):
                await self._attempt

    async def _listen(self, attempt: Attempt) -> asyncio.Server:
        async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            with suppress(OSError, ValueError, TimeoutError, asyncio.IncompleteReadError):
                async with asyncio.timeout(10):
                    method, target, _ = (await reader.readline()).decode("latin-1").split(" ")
                    while (await reader.readline()).strip():
                        pass
                    address = urlsplit(target)
                    values = dict(parse_qsl(address.query))
                    # Any page can call this address. Only OpenAI's answer knows the state.
                    ours = method == "GET" and address.path == CALLBACK and secrets.compare_digest(values.get("state", "").encode(), attempt.state.encode())
                    if ours and not attempt.answer.done():
                        attempt.answer.set_result(values)
                    text = "로그인 결과를 앱에서 확인하세요. 이 탭은 닫아도 됩니다." if ours else "이 주소는 로그인할 때만 씁니다."
                    page = PAGE.format(text=text).encode()
                    writer.write((f"HTTP/1.1 {'200 OK' if ours else '404 Not Found'}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {len(page)}\r\n"
                                  "Cache-Control: no-store\r\nReferrer-Policy: no-referrer\r\nConnection: close\r\n\r\n").encode() + page)
                    await writer.drain()
            writer.close()

        try:
            return await asyncio.start_server(answer, "127.0.0.1", self._port)
        except OSError:
            return await asyncio.start_server(answer, "127.0.0.1", 0)

    async def _follow(self, attempt: Attempt) -> None:
        try:
            async with asyncio.timeout(self._patience):
                values = await attempt.answer
            await self._accept(attempt, values)
            if self.may_use_plan and self.when_signed_in:
                with suppress(ProviderError):
                    await self.when_signed_in()
        except TimeoutError:
            self.problem = "timeout"
        except SignInError as exc:
            self.problem = str(exc)
        except Refused as exc:
            logger.warning("OpenAI refused the sign-in: %s", exc.code)
            self.problem = "refused"
        except httpx.HTTPError as exc:
            logger.warning("The sign-in did not reach OpenAI: %s", type(exc).__name__)
            self.problem = "unreachable"
        except OSError as exc:
            logger.warning("The login could not be saved: %s", type(exc).__name__)
            self.problem = "not_saved"
        except Exception as exc:
            # Its text could hold a part of the answer.
            logger.error("The sign-in ended with %s", type(exc).__name__)
            self.problem = "refused"

    async def _accept(self, attempt: Attempt, values: dict[str, str]) -> None:
        if error := values.get("error"):
            raise SignInError("denied" if error == "access_denied" else "refused")
        client_id = values.get("client_id", "") or attempt.client_id
        if (not values.get("code") or client_id in ("", "dynamic_agent_client") or attempt.client_id not in ("", client_id)
                or values.get("iss", self.openai.issuer) != self.openai.issuer):
            raise SignInError("incomplete")
        try:
            answer = await self._token({
                "grant_type": "authorization_code", "client_id": client_id, "code": values["code"], "code_verifier": attempt.verifier,
                "redirect_uri": attempt.redirect, "resource": self.openai.api})
        except Refused as exc:
            if exc.code == "invalid_grant":
                # OpenAI wants the next attempt to use the registration of this one, not to make another.
                # One that is refused again is given up.
                issued = {} if attempt.client_id else {"issuedId": client_id}
                await asyncio.to_thread(self._store.write, NAME, {**{name: value for name, value in self._record.items() if name != "issuedId"}, **issued})
            raise
        async with web_client(20) as client:
            keys = (await client.get(self.openai.keys)).raise_for_status().json()["keys"]
        claims = verified_claims(answer.get("id_token", ""), keys, self.openai.issuer, client_id, attempt.nonce)
        if attempt.subject not in ("", claims["sub"]):
            # The client ID stays with the account that registered it.
            raise SignInError("other_account")
        before = self._record
        await self._save({
            "hostId": before["hostId"], "welcomed": bool(before.get("welcomed")), "clientId": client_id, "subject": claims["sub"],
            "email": str(claims.get("email") or claims.get("name") or "")}, answer)

    # Tokens
    async def _token(self, form: dict[str, str]) -> dict:
        async with web_client(20) as client:
            response = await client.post(f"{self.openai.accounts}/oauth/token", data=form)
        if response.status_code >= 500:
            response.raise_for_status()
        try:
            answer = response.json()
        except ValueError:
            answer = {}
        if response.status_code != 200 or not isinstance(answer, dict) or not answer.get("access_token"):
            error = answer.get("error") if isinstance(answer, dict) else ""
            raise Refused(str(error.get("code") if isinstance(error, dict) else error or response.status_code))
        return answer

    async def _save(self, account: dict, answer: dict) -> None:
        """Everything together: an old refresh token does not work with a new access token."""
        await asyncio.to_thread(self._store.write, NAME, {
            **account, "accessToken": answer["access_token"], "refreshToken": answer.get("refresh_token", ""),
            "expiresAt": time.time() + float(answer.get("expires_in", 3600)),
            "scopes": str(answer["scope"]).split() if "scope" in answer else account.get("scopes", [])})

    async def access_token(self, refused: str = "") -> str:
        """A token for the next request. ``refused`` is one that OpenAI did not accept."""
        if not self.signed_in:
            raise ProviderError("signed_out", "ChatGPT 로그인이 필요합니다. 앱의 번역 설정에서 로그인하세요.", 401)
        if not self.may_use_plan:
            raise ProviderError("unauthorized", "ChatGPT 요금제를 쓰는 것이 허용되지 않았습니다. 앱의 번역 설정에서 허용하세요.", 403)
        record = self._record
        if record["accessToken"] == refused or record["expiresAt"] - time.time() < RENEW_BEFORE:
            if self._renewal is None or self._renewal.done():
                self._renewal = asyncio.create_task(self._renew())
            # Every renewal replaces the refresh token, so there is only one at a
            # time, and it ends even when the page that needed it is cancelled.
            await asyncio.shield(self._renewal)
            if not self.signed_in:
                raise ProviderError("signed_out", "ChatGPT에서 로그아웃했습니다.", 401)
        return self._record["accessToken"]

    async def _renew(self) -> None:
        record = self._record
        try:
            answer = await self._token({
                "grant_type": "refresh_token", "client_id": record["clientId"], "refresh_token": record["refreshToken"], "resource": self.openai.api})
        except Refused as exc:
            logger.warning("The ChatGPT login could not be renewed: %s", exc.code)
            if exc.code in ENDED:
                await self._forget_tokens()
                raise ProviderError("signed_out", "ChatGPT 로그인이 끝났습니다. 앱의 번역 설정에서 다시 로그인하세요.", 401) from None
            raise ProviderError("unavailable", "ChatGPT 로그인을 이어 가지 못했습니다.") from None
        except httpx.HTTPError as exc:
            raise ProviderError("unavailable", "OpenAI에 연결할 수 없습니다.") from exc
        await self._save({**record, "refreshToken": ""}, answer)

    async def _forget_tokens(self) -> None:
        await asyncio.to_thread(self._store.write, NAME, {name: value for name, value in self._record.items() if name not in TOKENS})

    async def sign_out(self) -> bool:
        """Whether OpenAI confirmed that the login ended. This PC forgets it in any case."""
        await self.cancel()
        self._leaving = True
        self.problem = ""
        try:
            if self._renewal and not self._renewal.done():
                with suppress(ProviderError):
                    await asyncio.shield(self._renewal)
            record = self._record
            if not record.get("refreshToken"):
                return True
            form = {"token": record["refreshToken"], "token_type_hint": "refresh_token", "client_id": record["clientId"]}
            for pause in (0, 1, 2):
                await asyncio.sleep(pause)
                with suppress(httpx.HTTPError):
                    async with web_client(10) as client:
                        response = await client.post(f"{self.openai.accounts}/oauth/revoke", data=form)
                    if response.status_code < 500:
                        return response.status_code == 200
            return False
        finally:
            await self._forget_tokens()
            self._leaving = False

    async def close(self) -> None:
        await self.cancel()
