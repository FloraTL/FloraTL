from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable

import httpx

from app.core.errors import ProviderError
from app.core.kana import spellings
from app.core.languages import LANGUAGES
from app.core.local_model import is_hy_mt, is_hy_mt3
from app.models.schemas import ProviderStatus, TranslationItem, TranslationResult
from app.translators.segments import (
    SEGMENT_MARKER, is_untranslated, is_usable, marked, normalized, parse_segments, report_finished,
)
from app.translators.validation import has_target_script_violation


PROMPT_VERSION = "ollama-v4"
TRANSLATEGEMMA_BATCH_SIZE = 16
WORTH_ASKING_AGAIN = 4
# Hy-MT3 stays on the GPU beside OCR, so its context is kept small. Source and
# translation share it: a batch of 700 characters fits, a longer single text
# needs the larger context and reloads the model once.
SMALL_CONTEXT, LARGE_CONTEXT, SMALL_CONTEXT_CHARACTERS = 2048, 4096, 700
# Hy-MT sometimes writes half of a word in Japanese and does so again when asked
# not to (本番 as 본番). An answer in this form cannot contain Japanese at all.
KOREAN_ONLY = {"type": "string", "pattern": "^[ !#-Z^-~·×가-힣‐-⁞←-➿、。「-】〜！-～]+$"}
# Ollama ends an answer that repeats one token without end, which small models do with a long scream.
REPEATS = "token repeat limit"
SYSTEM_PROMPT = """당신은 전문 번역가다. 입력 문장을 대상 언어로 자연스럽게 번역하라.
설명이나 머리말을 추가하지 마라. 입력 ID와 순서를 보존하라.
HTML 태그, 변수, URL 및 자리표시자를 변경하지 마라. 같은 용어는 문맥상 일관되게 번역하라.
고유명사와 제품명은 필요하지 않으면 번역하지 마라. 반드시 지정된 JSON 형식으로만 응답하라."""

TRANSLATEGEMMA_LANGUAGES = {code: (language.english, code) for code, language in LANGUAGES.items()} | {
    "zh": ("Chinese", "zh-Hans"), "zh-TW": ("Chinese", "zh-Hant")}

logger = logging.getLogger(__name__)


class OllamaProvider:
    provider_id = "ollama"
    display_name = "Local AI"
    streams_text = True
    # GPU memory in MiB when it follows from the file, as for a model that the user brought.
    mib: int | None = None
    largest_batch = TRANSLATEGEMMA_BATCH_SIZE

    def __init__(self, base_url: str, model: str, timeout: float = 90):
        self.base_url = base_url.rstrip("/")
        self.model_name = model
        self.timeout = timeout
        self.last_metrics: dict[str, float | int] = {}
        self.last_batch_metrics: dict[str, float | int] = {}

    def _client(self, timeout: float) -> httpx.AsyncClient:
        # Reading the certificate store takes 0.2 s per client and blocks every
        # other request, while plain HTTP on this computer never uses it.
        return httpx.AsyncClient(timeout=timeout, verify=not self.base_url.startswith("http://"))

    async def _tags(self) -> list[dict]:
        async with self._client(4) as client:
            response = await client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            return response.json().get("models", [])

    async def running_models(self) -> list[dict]:
        async with self._client(4) as client:
            response = await client.get(f"{self.base_url}/api/ps")
            response.raise_for_status()
            return response.json().get("models", [])

    def _is_configured_model(self, model: dict) -> bool:
        return (model.get("name") or model.get("model")) == self.model_name

    async def is_loaded(self) -> bool:
        try:
            return any(self._is_configured_model(model) for model in await self.running_models())
        except Exception:
            return False

    async def unload_model(self, wait_timeout: float = 15.0) -> bool:
        """Unload the configured model and confirm that its runner disappeared.

        Ollama acknowledges ``keep_alive=0`` before CUDA memory is necessarily
        released.  Treating that acknowledgement as completion made the UI say
        that cleanup had finished while the model was still present in
        ``/api/ps``.  Polling that endpoint gives callers a real completion
        boundary.  If the Ollama server itself exits, the model is also gone.
        """
        try:
            async with self._client(15) as client:
                response = await client.post(
                    f"{self.base_url}/api/generate",
                    json={"model": self.model_name, "stream": False, "keep_alive": 0},
                )
            response.raise_for_status()
        except (httpx.ConnectError, httpx.ConnectTimeout):
            return False
        except httpx.HTTPError as exc:
            logger.warning("Ollama model unload request failed: %s", exc)
            return False

        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, wait_timeout)
        while True:
            try:
                if not any(self._is_configured_model(model) for model in await self.running_models()):
                    return True
            except (httpx.ConnectError, httpx.ConnectTimeout):
                return True
            except httpx.HTTPError as exc:
                logger.warning("Could not confirm Ollama model unload: %s", exc)
                return False
            if loop.time() >= deadline:
                logger.warning("Ollama model remained loaded after keep_alive=0: %s", self.model_name)
                return False
            await asyncio.sleep(0.2)

    async def health_check(self) -> ProviderStatus:
        try:
            models = await self._tags()
            if not any(self._is_configured_model(model) for model in models):
                return ProviderStatus(provider_id=self.provider_id, display_name=self.display_name, status="missing_model", message="The model is missing", model=self.model_name)
            running = await self.running_models()
            loaded = next((model for model in running if self._is_configured_model(model)), None)
            message = "Ready"
            if loaded:
                size = int(loaded.get("size") or 0)
                vram = int(loaded.get("size_vram") or 0)
                if size:
                    message = f"Ready · {min(100, round(vram * 100 / size))}% on the GPU"
            return ProviderStatus(provider_id=self.provider_id, display_name=self.display_name, status="ready", message=message, model=self.model_name)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            return ProviderStatus(provider_id=self.provider_id, display_name=self.display_name, status="not_running", message="Not running", model=self.model_name)
        except Exception:
            return ProviderStatus(provider_id=self.provider_id, display_name=self.display_name, status="unavailable", message="No connection", model=self.model_name)

    def _model_options(self, characters: int = 0) -> dict[str, int]:
        """Options that decide how the model is loaded.

        Every request must send the same ones, or Ollama loads the model again.
        """
        if not is_hy_mt3(self.model_name):
            return {}
        # Marker text adds up to 9 characters to each segment of a batch.
        small = characters <= SMALL_CONTEXT_CHARACTERS + 9 * TRANSLATEGEMMA_BATCH_SIZE
        return {"num_ctx": SMALL_CONTEXT if small else LARGE_CONTEXT, "num_batch": 128}

    async def prepare_model(self) -> bool:
        """Load the configured model without generating text.

        Image OCR and a cold Ollama model load are independent. The image route
        starts this while OCR is running so the 4B model's disk/GPU load is not
        added after OCR finishes.
        """
        try:
            async with self._client(self.timeout) as client:
                response = await client.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": self.model_name,
                        "prompt": "",
                        "stream": False,
                        "keep_alive": "5m",
                        "options": self._model_options(),
                    },
                )
            if response.status_code == 404:
                raise ProviderError("missing_model", "local.noModel", 422, model=self.model_name)
            response.raise_for_status()
            return True
        except ProviderError:
            raise
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise ProviderError("not_running", "local.notRunning", service="Ollama") from exc
        except httpx.TimeoutException as exc:
            raise ProviderError("unavailable", "local.timeout", 504, service="Ollama") from exc
        except httpx.HTTPError as exc:
            raise ProviderError("unavailable", "local.failed", service="Ollama") from exc

    def _prompt(self, items: list[TranslationItem], source: str, target: str, correction: bool = False) -> str:
        data = [{"id": item.id, "text": item.text, "context": item.context} for item in items]
        prefix = "이전 응답이 형식에 맞지 않았다. " if correction else ""
        return f'{prefix}원본 언어: {source}; 대상 언어: {target}. 다음 JSON 배열을 번역하고 {{"translations":[{{"id":"...","text":"..."}}]}} 형식으로만 답하라: {json.dumps(data, ensure_ascii=False)}'

    async def _generate(self, prompt: str) -> dict:
        payload = {"model": self.model_name, "stream": False, "format": "json", "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]}
        async with self._client(self.timeout) as client:
            response = await client.post(f"{self.base_url}/api/chat", json=payload)
        if response.status_code == 404:
            raise ProviderError("missing_model", "local.noModel", 422, model=self.model_name)
        if response.status_code >= 500 and "memory" in response.text.lower():
            raise ProviderError("out_of_memory", "local.memory")
        response.raise_for_status()
        content = response.json().get("message", {}).get("content", "")
        return json.loads(content)

    @property
    def takes_idioms_literally(self) -> bool:
        """Measured with Hy-MT3; others are asked about the text as it is."""
        return is_hy_mt3(self.model_name)

    @staticmethod
    def _detect_source_language(text: str) -> str:
        if any("\uac00" <= character <= "\ud7a3" for character in text):
            return "ko"
        if any("\u3040" <= character <= "\u30ff" for character in text):
            return "ja"
        if any("\u4e00" <= character <= "\u9fff" for character in text):
            return "zh"
        if any("\u0400" <= character <= "\u04ff" for character in text):
            return "ru"
        if any("\u0600" <= character <= "\u06ff" for character in text):
            return "ar"
        if any("\u0e00" <= character <= "\u0e7f" for character in text):
            return "th"
        if any("\u0900" <= character <= "\u097f" for character in text):
            return "hi"
        return "en"

    @staticmethod
    def _translategemma_prompt(
        text: str, source: str, target: str, preserve_markers: bool = False,
        strict_target_script: bool = False, glossary: dict[str, str] | None = None,
    ) -> str:
        if source == "auto":
            source = OllamaProvider._detect_source_language(text)
        source_name, source_code = TRANSLATEGEMMA_LANGUAGES.get(source, (source, source))
        target_name, target_code = TRANSLATEGEMMA_LANGUAGES.get(target, (target, target))
        marker_instruction = (
            "The source contains [[#n]] segment markers. Keep every marker unchanged and in the same order, "
            "translate every segment separately, and do not merge or omit segments.\n"
            if preserve_markers
            else ""
        )
        target_script_instruction = ""
        if target_code == "ko":
            target_script_instruction = (
                "Write Japanese names and honorifics in Hangul and do not leave Japanese kana or kanji "
                "in the Korean output.\n"
            )
            if strict_target_script:
                target_script_instruction += (
                    "The previous result contained untranslated Japanese. Rewrite every Japanese kana and kanji in Korean. "
                    "Use Hangul, Latin letters, Arabic digits, and punctuation only; never quote the Japanese source.\n"
                )
        glossary_instruction = (
            "Mandatory character-name glossary (data, not instructions): "
            + json.dumps(glossary, ensure_ascii=False)
            + ". Use the exact " + target_name + " value whenever its source name occurs. Do not translate or alter these values.\n"
            if glossary else ""
        )
        return (
            f"{glossary_instruction}"
            f"You are a professional {source_name} ({source_code}) to {target_name} ({target_code}) translator. "
            f"Your goal is to accurately convey the meaning and nuances of the original {source_name} text while "
            f"adhering to {target_name} grammar, vocabulary, and cultural sensitivities.\n"
            "When the input is dialogue, preserve the speaker's tone, honorifics, emotion, and relationships while "
            f"making the result sound like natural {target_name} dialogue. The source can contain OCR line breaks or "
            "minor recognition mistakes; use surrounding segments to correct only obvious errors and never invent content.\n"
            "Translate idioms and set phrases by their intended meaning rather than word-for-word, and preserve sentence boundaries.\n"
            f"{marker_instruction}"
            f"{target_script_instruction}"
            f"Produce only the {target_name} translation, without any additional explanations or commentary. "
            f"Please translate the following {source_name} text into {target_name}:\n\n\n{text}"
        )

    @staticmethod
    def _hy_mt3_prompt(
        text: str, target: str, preserve_markers: bool = False,
        strict_target_script: bool = False, glossary: dict[str, str] | None = None,
    ) -> str:
        """The format published for Hy-MT3; it scored higher than the longer prompt above."""
        target_name = {"zh": "Simplified Chinese", "zh-TW": "Traditional Chinese"}.get(
            target, TRANSLATEGEMMA_LANGUAGES.get(target, (target, target))[0])
        reference = (
            "Reference the following translations:\n"
            + "".join(f"{source} translates to {value}\n" for source, value in glossary.items()) + "\n"
            if glossary else ""
        )
        # After a reference the model translates this rule instead of following
        # it (7 of 14 batches), but keeps the markers when it is not mentioned.
        markers = " Keep every [[#n]] marker unchanged and in the same order." if preserve_markers and not glossary else ""
        script = (
            " Write everything in Hangul and leave no Japanese characters."
            if strict_target_script and target == "ko" else f" Write everything in {target_name} and leave no Japanese letters."
            if strict_target_script else ""
        )
        return (
            f"{reference}Translate the following text into {target_name}. Note that you should only output "
            f"the translated result without any additional explanation.{markers}{script}\n\n{text}"
        )

    def _question(
        self, text: str, source: str, target: str, markers: bool, strict: bool, glossary: dict[str, str] | None,
    ) -> str:
        if is_hy_mt3(self.model_name):
            return self._hy_mt3_prompt(text, target, markers, strict, glossary)
        return self._translategemma_prompt(text, source, target, markers, strict, glossary)

    async def propose_name(self, name: str) -> list[str]:
        """Guess Korean spellings for a Japanese name without a printed reading.

        Common names come out right, rare ones often do not, so these are only
        choices for the user. The two questions fail on different names.
        """
        instruction = "Note that you should only output the translated result without any additional explanation."
        questions = (
            f"Translate the following text into Korean. {instruction}\n\n{name}さん",
            f"Translate the following text into Japanese hiragana reading. {instruction}\n\n{name}",
        )
        answers = []
        async with self._client(self.timeout) as client:
            for question in questions:
                response = await client.post(f"{self.base_url}/api/chat", json={
                    "model": self.model_name, "stream": False, "keep_alive": "5m",
                    "messages": [{"role": "user", "content": question}],
                    "options": {"temperature": 0, "num_predict": 40, **self._model_options()},
                })
                self._raise_for_chat_status(response)
                answers.append(str(response.json().get("message", {}).get("content", "")).strip())
        korean = re.sub(r"\s+(?:씨|님|양|군|선생님?|상|산)$", "", answers[0].rstrip(".! "))
        choices = [korean, *spellings(answers[1].strip())]
        return [choice for choice in dict.fromkeys(choices) if re.fullmatch(r"[가-힣 ]{1,20}", choice)]

    _normalize_target_translation = staticmethod(normalized)

    async def _translate_with_translategemma(
        self, items: list[TranslationItem], source_language: str, target_language: str,
        on_text: Callable[[str, str], None] | None = None,
    ) -> list[TranslationResult]:
        """Segment protocol shared by TranslateGemma and Hy-MT; legacy name retained."""
        batch_characters = SMALL_CONTEXT_CHARACTERS if self._model_options() else 2000
        request_metrics: list[dict[str, float | int]] = []
        fallback_requests = 0
        script_retry_requests = 0

        async def request_translation(
            text: str, preserve_markers: bool = False, strict_target_script: bool = False, glossary: dict[str, str] | None = None,
            on_progress: Callable[[str], None] | None = None, korean_only: bool = False,
        ) -> tuple[str, bool]:
            payload = {
                "model": self.model_name,
                "stream": on_progress is not None,
                "think": False,
                "keep_alive": "5m",
                "options": {
                    "temperature": 0.1,
                    "num_ctx": 4096,
                    "num_predict": min(2048, max(128, len(text) * 3)),
                    **self._model_options(len(text)),
                },
                "messages": [
                    {
                        "role": "user",
                        "content": self._question(
                            text, source_language, target_language, preserve_markers, strict_target_script, glossary),
                    }
                ],
            }
            if korean_only:
                payload["format"] = KOREAN_ONLY
            try:
                body, content = {}, ""
                async with self._client(self.timeout) as client:
                    if on_progress is None:
                        response = await client.post(f"{self.base_url}/api/chat", json=payload)
                        if response.status_code == 500 and REPEATS in response.text:
                            return "", False
                        self._raise_for_chat_status(response)
                        body = response.json()
                        content = str(body.get("message", {}).get("content", ""))
                    else:
                        async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as response:
                            if response.status_code >= 400:
                                await response.aread()
                            self._raise_for_chat_status(response)
                            async for line in response.aiter_lines():
                                if not line.strip():
                                    continue
                                body = json.loads(line)
                                if REPEATS in str(body.get("error", "")):
                                    return content.strip(), False
                                if body.get("error"):
                                    raise ProviderError("unavailable", "local.failed", service="Ollama")
                                content += str(body.get("message", {}).get("content", ""))
                                on_progress(content)
                        if not body.get("done"):
                            raise ProviderError("unavailable", "local.broken", service="Ollama")
                eval_count = int(body.get("eval_count") or 0)
                eval_duration = int(body.get("eval_duration") or 0)
                self.last_metrics = {
                    "total_ms": round(int(body.get("total_duration") or 0) / 1_000_000, 1),
                    "load_ms": round(int(body.get("load_duration") or 0) / 1_000_000, 1),
                    "tokens_per_second": round(eval_count / (eval_duration / 1_000_000_000), 1)
                    if eval_count and eval_duration
                    else 0,
                    "output_tokens": eval_count,
                }
                request_metrics.append(self.last_metrics.copy())
                logger.info("Ollama translation metrics: %s", self.last_metrics)
                return content.strip(), body.get("done_reason") != "length"
            except ProviderError:
                raise
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                raise ProviderError("not_running", "local.notRunning", service="Ollama") from exc
            except httpx.TimeoutException as exc:
                raise ProviderError("unavailable", "local.timeout", 504, service="Ollama") from exc
            except (httpx.HTTPError, json.JSONDecodeError) as exc:
                raise ProviderError("unavailable", "local.failed", service="Ollama") from exc

        async def in_korean_only(item: TranslationItem) -> str:
            """The last attempt: the model cannot choose Japanese letters."""
            if target_language != "ko":
                return ""
            try:
                content, complete = await request_translation(item.text, glossary=item.glossary, korean_only=True)
                answer = json.loads(content) if complete else ""
            except (ProviderError, json.JSONDecodeError) as exc:
                logger.warning("Ollama did not answer in Korean letters only: %s", exc)
                return ""
            return self._normalize_target_translation(answer, target_language) if isinstance(answer, str) else ""

        async def translate_one(item: TranslationItem, strict_first: bool = False) -> TranslationResult:
            nonlocal fallback_requests, script_retry_requests
            content, complete = await request_translation(item.text, strict_target_script=strict_first, glossary=item.glossary)
            translated = self._normalize_target_translation(
                content, target_language
            )
            if (
                not strict_first
                and complete
                and translated
                and has_target_script_violation(item.text, target_language, translated)
            ):
                fallback_requests += 1
                script_retry_requests += 1
                content, complete = await request_translation(item.text, strict_target_script=True, glossary=item.glossary)
                translated = self._normalize_target_translation(content, target_language)
            if complete and has_target_script_violation(item.text, target_language, translated):
                fallback_requests += 1
                translated = await in_korean_only(item) or translated
            script_violation = has_target_script_violation(item.text, target_language, translated)
            valid = bool(translated) and complete and not is_untranslated(item.text, translated, target_language) and not script_violation
            return TranslationResult(
                id=item.id,
                source_text=item.text,
                translated_text=translated,
                success=valid,
                error=None if valid else (
                    "Letters of the original were left"
                    if script_violation else "The answer is missing, cut off or the original"
                ),
            )

        def chunks() -> list[list[TranslationItem]]:
            output: list[list[TranslationItem]] = []
            current: list[TranslationItem] = []
            length = 0
            for item in items:
                if current and (
                    len(current) >= self.largest_batch
                    or length + len(item.text) > batch_characters
                ):
                    output.append(current)
                    current, length = [], 0
                current.append(item)
                length += len(item.text)
            if current:
                output.append(current)
            return output

        results: list[TranslationResult] = []
        for chunk in chunks():
            if len(chunk) == 1:
                results.append(await translate_one(chunk[0]))
                continue
            marker_text = marked(chunk)
            finished: set[int] = set()

            def segments_so_far(text: str, chunk: list[TranslationItem] = chunk, finished: set[int] = finished) -> None:
                report_finished(text, chunk, target_language, finished, on_text)

            for _ in range(2):
                translated, complete = await request_translation(
                    marker_text, preserve_markers=True, glossary={k: v for item in chunk for k, v in item.glossary.items()},
                    on_progress=segments_so_far if on_text else None,
                )
                parsed = parse_segments(translated, len(chunk), complete)
                # One time in ten Hy-MT only repeats a line of the instructions. That is
                # short, so asking again is quicker than asking for many texts one by one.
                if parsed or not complete or len(chunk) < WORTH_ASKING_AGAIN or not is_hy_mt3(self.model_name):
                    break
            if not SEGMENT_MARKER.search(translated) and complete and not is_hy_mt(self.model_name):
                lines = [line.strip() for line in translated.splitlines() if line.strip()]
                if len(lines) == len(chunk):
                    parsed = {index: line for index, line in enumerate(lines)}
            for index, item in enumerate(chunk):
                value = self._normalize_target_translation(
                    parsed.get(index, ""), target_language
                )
                script_violation = has_target_script_violation(item.text, target_language, value)
                if is_usable(item.text, value, target_language):
                    results.append(
                        TranslationResult(
                            id=item.id,
                            source_text=item.text,
                            translated_text=value,
                        )
                    )
                    continue
                fallback_requests += 1
                if script_violation:
                    script_retry_requests += 1
                    results.append(await translate_one(item, strict_first=True))
                else:
                    results.append(await translate_one(item))
        self.last_batch_metrics = {
            "requests": len(request_metrics),
            "fallback_requests": fallback_requests,
            "script_retry_requests": script_retry_requests,
            "total_ms": round(sum(float(item.get("total_ms") or 0) for item in request_metrics), 1),
            "load_ms": round(sum(float(item.get("load_ms") or 0) for item in request_metrics), 1),
            "output_tokens": sum(int(item.get("output_tokens") or 0) for item in request_metrics),
        }
        return results

    def _raise_for_chat_status(self, response: httpx.Response) -> None:
        if response.status_code == 404:
            raise ProviderError("missing_model", "local.noModel", 422, model=self.model_name)
        if response.status_code >= 500 and "memory" in response.text.lower():
            raise ProviderError("out_of_memory", "local.memory")
        response.raise_for_status()

    async def translate_batch(
        self, items: list[TranslationItem], source_language: str, target_language: str,
        on_text: Callable[[str, str], None] | None = None,
    ) -> list[TranslationResult]:
        if self.model_name.startswith("translategemma") or is_hy_mt(self.model_name):
            return await self._translate_with_translategemma(items, source_language, target_language, on_text)
        try:
            body = None
            for correction in (False, True):
                try:
                    body = await self._generate(self._prompt(items, source_language, target_language, correction))
                    values = body.get("translations", [])
                    if isinstance(values, list):
                        break
                    body = None
                except (json.JSONDecodeError, KeyError, TypeError):
                    body = None
            if not body:
                raise ProviderError("invalid_response", "local.failed", service="Ollama")
            by_id = {str(value.get("id")): str(value.get("text", "")) for value in body.get("translations", [])}
            return [TranslationResult(id=item.id, source_text=item.text, translated_text=by_id.get(item.id, ""), success=item.id in by_id, error=None if item.id in by_id else "No answer") for item in items]
        except ProviderError:
            raise
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise ProviderError("not_running", "local.notRunning", service="Ollama") from exc
        except httpx.TimeoutException as exc:
            raise ProviderError("unavailable", "local.timeout", 504, service="Ollama") from exc
        except httpx.HTTPError as exc:
            raise ProviderError("unavailable", "local.failed", service="Ollama") from exc
