"""Translate through the vendor's own command line program and the login it holds.

The unmodified program does the talking and keeps the login; this app neither
reads nor stores it. That suits one person on their own computer.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from app.core.errors import ProviderError
from app.models.schemas import ProviderStatus
from app.translators.cli_process import CLIProcess, environment_without
from app.translators.prompted import Answer, PromptedProvider


logger = logging.getLogger(__name__)

SPARE_SECONDS = 120
CREATE_NEW_CONSOLE = 0x00000010
CREATE_BREAKAWAY_FROM_JOB = 0x01000000
# The program needs neither this app's settings nor another vendor's key, and
# its own key or endpoint would replace the subscription and be billed separately.
PRIVATE_VARIABLES = ("WIT_", "ANTHROPIC_", "CLAUDE", "OPENAI_", "CODEX_", "GEMINI_", "GOOGLE_")
LIMIT = re.compile(r"\blimit\b|quota|too many requests|\b429\b", re.IGNORECASE)
OUTDATED = re.compile(r"unknown option", re.IGNORECASE)
LOGIN = re.compile(r"log ?in|logged out|authenticat|unauthori[sz]ed|oauth|\b401\b", re.IGNORECASE)
MODEL = re.compile(r"(selected|invalid) model|model.{0,80}(not (exist|found|available|recognized)|access)", re.IGNORECASE)
LOGIN_HINT = "앱의 번역 설정에서 로그인을 누르세요."


class CLIProvider(PromptedProvider):
    provider_id: str
    service: str
    # The program that waits, the command it was started with, and what ends it.
    _spare: tuple[CLIProcess, list[str], asyncio.TimerHandle] | None = None
    _login: tuple[float, str | None] = (0.0, None)

    def __init__(self, choice: Callable[[], tuple[str, str]], folder: Path, program: str = "", timeout: float = 90) -> None:
        # Model and effort, asked for each time, because the user can change them meanwhile.
        self._choice = choice
        self.folder = folder
        self.configured_program = program
        self.timeout = timeout
        self.last_answers = []

    def program(self) -> str | None:
        raise NotImplementedError

    def command(self, program: str) -> list[str]:
        """What translates ``request`` with the chosen model, and with neither tools nor personal settings."""
        raise NotImplementedError

    def sign_in_command(self, program: str) -> list[str]:
        raise NotImplementedError

    async def models(self) -> list[dict[str, object]]:
        """The models of this login with their efforts, as the program lists them. Nothing is sent to a model."""
        raise NotImplementedError

    def request(self, message: str) -> str:
        raise NotImplementedError

    def read(self, event: dict, answer: Answer) -> None:
        """Note in ``answer`` what a line of the program's output says."""
        raise NotImplementedError

    async def _find_login(self, program: str) -> str | None:
        """A short description of the login, or None without one."""
        raise NotImplementedError

    @property
    def display_name(self) -> str:
        return f"{self.service} 구독"

    @property
    def model_name(self) -> str:
        """Part of the cache key, so another model or effort is translated anew."""
        return " · ".join(filter(None, self._choice()))

    def environment(self) -> dict[str, str]:
        return environment_without(PRIVATE_VARIABLES)

    def installed_program(self) -> str:
        program = self.program()
        if not program:
            raise ProviderError("not_installed", f"{self.service} 프로그램이 설치되지 않았습니다.", 422)
        return program

    async def _output(self, command: list[str], text: str = "", timeout: float = 15) -> tuple[int, list[str]]:
        """Run the program for something else than translating."""
        output: list[str] = []
        process = await asyncio.to_thread(CLIProcess, command, self.folder, self.environment())
        return await process.ask(text, output.append, timeout), output

    async def health_check(self) -> ProviderStatus:
        def status(state: str, message: str) -> ProviderStatus:
            return ProviderStatus(provider_id=self.provider_id, display_name=self.display_name, status=state, message=message, model=self.model_name)
        program = await asyncio.to_thread(self.program)
        if not program:
            return status("not_installed", f"{self.service} 프로그램이 설치되지 않음")
        try:
            login = await self.signed_in(program)
        except Exception:
            logger.warning("Could not check the %s login", self.provider_id, exc_info=True)
            return status("unavailable", "로그인 상태를 확인하지 못함")
        return status("ready", login) if login else status("signed_out", LOGIN_HINT)

    async def signed_in(self, program: str, seconds: float = 60) -> str | None:
        """The login, asked for again when what is known is older than ``seconds``."""
        checked, login = self._login
        if time.monotonic() - checked < seconds and login:
            return login
        login = await self._find_login(program)
        self._login = (time.monotonic(), login)
        return login

    def forget_login(self) -> None:
        self._login = (0.0, None)

    def _command(self) -> list[str]:
        return self.command(self.installed_program())

    def _start(self, command: list[str]) -> CLIProcess:
        try:
            return CLIProcess(command, self.folder, self.environment())
        except OSError as exc:
            raise ProviderError("unavailable", f"{self.service} 프로그램을 실행하지 못했습니다.") from exc

    async def prepare(self) -> None:
        """Start the program while OCR runs; it sends nothing until it is asked."""
        command = await asyncio.to_thread(self._command)
        if self._spare and self._spare[0].alive and self._spare[1] == command:
            return
        process = await asyncio.to_thread(self._start, command)
        await self.close()
        timer = asyncio.get_running_loop().call_later(SPARE_SECONDS, process.kill)
        self._spare = (process, command, timer)

    async def _process(self) -> CLIProcess:
        command = await asyncio.to_thread(self._command)
        # The waiting program was told to translate, not to spell names, and with the model chosen then.
        if self._spare and self._spare[1] == command:
            process, _, timer = self._spare
            self._spare = None
            timer.cancel()
            if process.alive:
                return process
        return await asyncio.to_thread(self._start, command)

    async def close(self) -> None:
        if self._spare:
            process, _, timer = self._spare
            self._spare = None
            timer.cancel()
            await asyncio.to_thread(process.kill)

    async def _ask(self, message: str, on_progress: Callable[[str], None] | None) -> Answer:
        process = await self._process()
        answer = Answer()

        def on_line(line: str) -> None:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                return
            if not isinstance(event, dict):
                return
            before = answer.text
            self.read(event, answer)
            if on_progress and answer.text != before:
                on_progress(answer.text)

        try:
            code = await process.ask(self.request(message), on_line, self.timeout)
        except TimeoutError as exc:
            raise ProviderError("unavailable", f"{self.service} 응답 시간이 초과되었습니다.", 504) from exc
        if answer.error or code or not answer.finished:
            raise self._failure(answer.error or process.errors)
        self.last_answers.append(answer)
        return answer

    def _failure(self, reason: str) -> ProviderError:
        logger.warning("%s failed: %s", self.provider_id, reason.strip()[-500:] or "no answer")
        if OUTDATED.search(reason):
            return ProviderError("unavailable", f"설치된 {self.service} 프로그램이 오래되었습니다. 업데이트한 뒤 다시 시도하세요.")
        if LIMIT.search(reason):
            return ProviderError("rate_limited", f"{self.display_name}의 사용 한도에 도달했습니다. 한도가 풀리거나 다른 번역 방식을 고르면 계속할 수 있습니다.", 429)
        if LOGIN.search(reason):
            return ProviderError("signed_out", f"{self.service} 로그인이 필요합니다. {LOGIN_HINT}", 401)
        if MODEL.search(reason):
            return ProviderError("missing_model", f"고른 {self.service} 모델을 쓸 수 없습니다. 앱의 번역 설정에서 다른 모델을 고르세요.", 422)
        return ProviderError("unavailable", f"{self.service}에서 번역을 받지 못했습니다.")


class ProgramSignIn:
    """The vendor's own sign-in, in a console window of its own.

    The browser may show a code instead of returning by itself, and the user
    pastes it there. Only whether the program still runs is looked at.
    """

    def __init__(self, provider: CLIProvider) -> None:
        self._provider = provider
        self._process: subprocess.Popen | None = None

    @property
    def waiting(self) -> bool:
        if self._process is not None and self._process.poll() is not None:
            # Whoever was signed in before may be somebody else now.
            self._process = None
            self._provider.forget_login()
        return self._process is not None

    def start(self) -> None:
        if self.waiting:
            return
        command = self._provider.sign_in_command(self._provider.installed_program())
        self._provider.folder.mkdir(parents=True, exist_ok=True)
        def run(flags: int) -> subprocess.Popen:
            # The same folder and variables as for translating, so that both use one login.
            return subprocess.Popen(command, cwd=self._provider.folder, env=self._provider.environment(), creationflags=flags)

        try:
            # It may start the browser, which would otherwise end together with the engine.
            self._process = run(CREATE_NEW_CONSOLE | CREATE_BREAKAWAY_FROM_JOB)
        except PermissionError:
            self._process = run(CREATE_NEW_CONSOLE)

    def cancel(self) -> None:
        if self.waiting:
            self._process.terminate()
