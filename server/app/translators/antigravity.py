"""Translate with the Google subscription the user is signed in to in Antigravity CLI.

Google's terms allow running the unmodified program without its screen (``agy -p``)
from another one, and forbid using its login anywhere else. So this app only runs it:
https://antigravity.google/terms
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
from collections.abc import Awaitable, Callable
from pathlib import Path

from app.core.errors import ProviderError
from app.translators.cli_process import CLIProcess, find_program
from app.translators.cli_provider import CLIProvider
from app.translators.prompted import Answer


EFFORTS = ("low", "medium", "high", "xhigh", "max")
# An agent without tools can do nothing but answer. This forbids them once more,
# and paid credits are not used when the plan's own share has run out.
SETTINGS = {"permissions": {"deny": ["command(*)", "read_file(*)", "write_file(*)", "read_url(*)", "mcp(*)"]}, "useG1Credits": False}
AGENT = """---
name: {name}
description: Translates text.
tools: []
excludeDefaultComponents: true
subagent: false
mainAgent: true
commandExecutionPolicy: "off"
---
{instructions}
"""


class AntigravityProvider(CLIProvider):
    provider_id = "antigravity"
    service = "Gemini"

    def __init__(self, choice: Callable[[], tuple[str, str]], choose: Callable[[str, str], Awaitable[None]], home: Path,
                 program: str = "", timeout: float = 90) -> None:
        """``home`` belongs to this app alone, because the program keeps what it was asked.

        The login is in Windows' own store, so it is the same as in the user's Antigravity.
        """
        super().__init__(choice, home / "work", program, timeout)
        self.home = home
        self._choose = choose

    def program(self) -> str | None:
        return find_program(self.configured_program, "agy", (
            Path(os.environ.get("LOCALAPPDATA", Path.home())) / "agy/bin/agy.exe",
            Path.home() / ".gemini/bin/agy.exe",
        ))

    def environment(self) -> dict[str, str]:
        return {**super().environment(), "USERPROFILE": str(self.home), "HOME": str(self.home)}

    def command(self, program: str) -> list[str]:
        model, effort = self._choice()
        # The program takes instructions only from a file, and a running one keeps those it began with.
        name = "translate-" + hashlib.sha256(self.instructions.encode()).hexdigest()[:8]
        agent = self.folder / ".agents/agents" / f"{name}.md"
        if not agent.is_file():
            agent.parent.mkdir(parents=True, exist_ok=True)
            agent.write_text(AGENT.format(name=name, instructions=self.instructions), encoding="utf-8", newline="\n")
        return [program, "--agent", name, "--model", f"{model}-{effort}" if effort else model, "--settings", json.dumps(SETTINGS),
                "--disable-slash-commands", "--input-format", "stream-json", "--output-format", "stream-json"]

    def sign_in_command(self, program: str) -> list[str]:
        return [program, "login"]

    async def models(self) -> list[dict[str, object]]:
        program = self.installed_program()
        try:
            code, output = await self._output([program, "models"], timeout=25)
        except (OSError, TimeoutError) as exc:
            raise ProviderError("unavailable", "Antigravity CLI에서 모델 목록을 받지 못했습니다.") from exc
        found: dict[str, dict[str, object]] = {}
        for line in output:
            # gemini-helium-low<tab>Gemini Helium (Low). Models of other companies have terms of their own,
            # and an orchestrator is several agents.
            listed = re.fullmatch(r"(gemini-[a-z0-9.-]+?)(?:-(low|medium|high|xhigh|max))?\s+(\S.*?)(?: \([A-Za-z]+\))?\s*", line)
            if not listed or "orchestrator" in listed[1]:
                continue
            model = found.setdefault(listed[1], {"id": listed[1], "name": listed[3], "older": False, "efforts": []})
            if listed[2]:
                model["efforts"] = sorted({*model["efforts"], listed[2]}, key=EFFORTS.index)
        if code or not found:
            raise ProviderError("invalid_response", "Gemini 모델 목록을 읽지 못했습니다. Antigravity CLI에 로그인했는지 확인하고 업데이트해 보세요.")
        if not self._choice()[0]:
            first = next(iter(found.values()))
            efforts = first["efforts"]
            await self._choose(str(first["id"]), "medium" if "medium" in efforts else efforts[0] if efforts else "")
        return list(found.values())

    def request(self, message: str) -> str:
        return json.dumps({"event": "user", "message": {"content": message}}, ensure_ascii=False) + "\n"

    def read(self, event: dict, answer: Answer) -> None:
        step, result = event.get("step_update") or {}, event.get("result")
        if step.get("step_type") == "tool":
            answer.error = "the program used a tool"
        elif step.get("step_type") == "agent_response":
            answer.text += step.get("text_delta") or ""
        if result:
            answer.finished = True
            answer.usage = {**(result.get("usage") or {}), "duration_seconds": result.get("duration_seconds")}
            if result.get("status") != "SUCCESS":
                answer.error = answer.error or str(result.get("error") or result.get("status"))
            else:
                answer.text = str(result.get("response") or answer.text)

    async def _find_login(self, program: str) -> str | None:
        # The answer also holds the account's address, which is neither used nor logged.
        code, _ = await self._output([program, "login", "--status"])
        return None if code else "Google 로그인됨"

    async def prepare(self) -> None:
        if not self._choice()[0]:
            await self.models()
        await super().prepare()

    async def _process(self) -> CLIProcess:
        if not self._choice()[0]:
            await self.models()
        return await super()._process()

    async def _ask(self, message: str, on_progress: Callable[[str], None] | None) -> Answer:
        try:
            return await super()._ask(message, on_progress)
        finally:
            await asyncio.shield(asyncio.to_thread(self._forget))

    async def close(self) -> None:
        await super().close()
        await asyncio.to_thread(self._forget)

    def _forget(self) -> None:
        """Delete the conversations and logs that the program has kept. It cannot be told not to keep them."""
        kept = self.home / ".gemini/antigravity-cli"
        for path in (*kept.rglob("*.log"), *kept.glob("implicit/*.pb")):
            try:
                path.unlink()
            except OSError:
                pass  # A program that still runs has it open.
        for conversation in kept.glob("conversations/*.db"):
            try:
                conversation.unlink()
            except OSError:
                continue
            for rest in kept.rglob(f"{conversation.stem}*"):
                if rest.is_file():
                    rest.unlink(missing_ok=True)
            shutil.rmtree(kept / "brain" / conversation.stem, ignore_errors=True)
