"""Translate with the user's ChatGPT plan, after they signed in with ChatGPT.

Only fields that OpenAI's description names for this use are sent. A failure
never moves the request to another way of paying.
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable

import httpx

from app.core.chatgpt_login import ChatGPTLogin, web_client
from app.core.errors import ProviderError
from app.core.preferences import RuntimePreferences
from app.models.schemas import ProviderStatus
from app.translators.prompted import Answer, PromptedProvider

logger = logging.getLogger(__name__)

TRIES = 3
# Offered when the list of models does not say which efforts a model knows.
USUAL_EFFORTS = ["low", "medium", "high"]


def _efforts(model: dict) -> list[str]:
    """OpenAI's page on this list names only the model's name, so the levels may be missing."""
    levels = model.get("supported_reasoning_levels")
    if not isinstance(levels, list):
        return USUAL_EFFORTS
    return [str(level.get("effort") if isinstance(level, dict) else level) for level in levels]


class RequestFailed(Exception):
    def __init__(self, status: int, code: str = "", param: str = "", started: bool = False) -> None:
        super().__init__(code or str(status))
        self.status, self.code, self.param, self.started = status, code, param, started


def _failure(status: int, body: object) -> RequestFailed:
    # Before a request is admitted the answer is {"detail": "..."}, without a code.
    error = body.get("error") if isinstance(body, dict) else None
    error = error if isinstance(error, dict) else {}
    return RequestFailed(status, str(error.get("code") or ""), str(error.get("param") or ""))


def explained(problem: RequestFailed) -> ProviderError:
    status, code = problem.status, problem.code
    if status == 429 or code == "subscription_sharing_usage_limit_exceeded":
        return ProviderError("rate_limited", "ChatGPT 사용 한도에 도달했습니다. 앱의 번역 설정에서 '사용량 관리'를 눌러 확인하세요.", 429)
    if code == "subscription_sharing_user_not_eligible":
        return ProviderError("unauthorized", "이 ChatGPT 계정이나 요금제로는 앱에서 번역할 수 없습니다.", 403)
    if status == 401:
        return ProviderError("signed_out", "ChatGPT 로그인이 확인되지 않았습니다. 앱의 번역 설정에서 다시 로그인하세요.", 401)
    if status == 403:
        return ProviderError("unauthorized", "OpenAI가 이 요청을 허용하지 않았습니다. 지역이나 계정의 제한일 수 있습니다.", 403)
    if problem.param.startswith("reasoning"):
        return ProviderError("invalid_effort", "고른 ChatGPT 모델에서 이 효율을 쓸 수 없습니다. 앱의 번역 설정에서 다른 효율을 고르세요.", 422)
    if status == 404 or code == "model_not_found" or problem.param == "model":
        return ProviderError("missing_model", "고른 ChatGPT 모델을 쓸 수 없습니다. 앱의 번역 설정에서 다른 모델을 고르세요.", 422)
    if status == 503:
        return ProviderError("unavailable", "지금은 ChatGPT를 쓸 수 없습니다. 잠시 뒤에 다시 시도하세요.")
    return ProviderError("unavailable", "ChatGPT에서 번역을 받지 못했습니다.")


class ChatGPTProvider(PromptedProvider):
    provider_id = "chatgpt"
    display_name = "ChatGPT 구독"

    def __init__(self, login: ChatGPTLogin, preferences: RuntimePreferences, timeout: float = 90) -> None:
        self.login = login
        self.preferences = preferences
        self.timeout = timeout
        self.last_answers = []

    @property
    def model(self) -> str:
        return str(self.preferences.reading["chatgptModel"])

    @property
    def effort(self) -> str:
        return str(self.preferences.reading["chatgptEffort"])

    @property
    def model_name(self) -> str:
        """Part of the cache key. Only the user changes it."""
        return " · ".join(filter(None, (self.model, self.effort)))

    async def health_check(self) -> ProviderStatus:
        # Without a request, because every one is counted.
        state, message = (("ready", "ChatGPT 요금제 사용") if self.login.may_use_plan
                          else ("unauthorized", "요금제 사용이 허용되지 않음") if self.login.signed_in else ("signed_out", "ChatGPT 로그인 필요"))
        return ProviderStatus(provider_id="chatgpt", display_name=self.display_name, status=state, message=message, model=self.model or None)

    async def models(self) -> list[dict[str, object]]:
        """The models of this account in OpenAI's order. The first one is used until the user chooses."""
        token = await self.login.access_token()
        try:
            async with web_client(20) as client:
                response = await client.get(f"{self.login.openai.api}/models", headers={"Authorization": f"Bearer {token}"})
            if response.status_code != 200:
                raise explained(RequestFailed(response.status_code))
            found = [{"id": str(model["slug"]), "name": str(model.get("display_name") or model["slug"]), "older": False, "efforts": _efforts(model)}
                     for model in response.json()["models"] if model.get("visibility") == "list"]
        except httpx.HTTPError as exc:
            raise ProviderError("unavailable", "OpenAI에 연결할 수 없습니다.") from exc
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ProviderError("invalid_response", "ChatGPT 모델 목록을 읽지 못했습니다.") from exc
        if found and not self.model:
            await self.preferences.set_reading({"chatgptModel": found[0]["id"]})
        return found

    async def close(self) -> None:
        await self.login.close()

    async def _ask(self, message: str, on_progress: Callable[[str], None] | None) -> Answer:
        if not self.model:
            await self.models()
        body = {"model": self.model, **({"reasoning": {"effort": self.effort}} if self.effort else {}), "instructions": self.instructions, "input": [{"role": "user", "content": message}],
                "store": False, "stream": True}
        token, renewed = await self.login.access_token(), False
        for pause in range(TRIES):
            try:
                async with asyncio.timeout(self.timeout):
                    answer = await self._request(body, token, on_progress)
                self.last_answers.append(answer)
                return answer
            except TimeoutError as exc:
                raise ProviderError("unavailable", "ChatGPT 응답 시간이 초과되었습니다.", 504) from exc
            except httpx.HTTPError as exc:
                raise ProviderError("unavailable", "ChatGPT의 답이 중간에 끊겼거나 OpenAI에 연결할 수 없습니다.") from exc
            except RequestFailed as exc:
                if exc.status == 401 and not renewed:
                    token, renewed = await self.login.access_token(refused=token), True
                elif exc.status == 503 and not exc.started and pause < TRIES - 1:
                    await asyncio.sleep(2 ** pause)
                else:
                    raise explained(exc) from None
        raise explained(RequestFailed(503))

    async def _request(self, body: dict, token: str, on_progress: Callable[[str], None] | None) -> Answer:
        answer = Answer(models=[body["model"]])
        # The time for the whole answer is limited by the caller.
        async with (web_client(httpx.Timeout(self.timeout, connect=15)) as client,
                    client.stream("POST", f"{self.login.openai.api}/responses", json=body, headers={"Authorization": f"Bearer {token}"}) as response):
            if response.status_code != 200:
                await response.aread()
                try:
                    problem = _failure(response.status_code, response.json())
                except ValueError:
                    problem = RequestFailed(response.status_code)
                logger.warning("ChatGPT refused a request: %s %s %s, request %s", problem.status, problem.code, problem.param, response.headers.get("x-request-id", ""))
                raise problem
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                try:
                    event = json.loads(line[5:])
                except ValueError:
                    continue
                kind = event.get("type")
                if kind == "response.output_text.delta":
                    answer.text += str(event.get("delta", ""))
                    if on_progress:
                        on_progress(answer.text)
                elif kind == "response.completed":
                    answer.finished = True
                    answer.usage = (event.get("response") or {}).get("usage") or {}
                    return answer
                elif kind in ("response.failed", "response.incomplete", "error"):
                    problem = _failure(500, {"error": (event.get("response") or {}).get("error") or event.get("error") or event})
                    problem.started = True
                    if problem.code in ("subscription_sharing_usage_unavailable", "subscription_sharing_user_unavailable"):
                        problem.status = 503
                    logger.warning("ChatGPT stopped with %s: %s, request %s", kind, problem.code, response.headers.get("x-request-id", ""))
                    raise problem
        # Without the last event the answer may lack its end.
        raise RequestFailed(500, "interrupted", started=True)
