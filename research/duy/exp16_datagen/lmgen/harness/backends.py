from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from lmgen.harness import rows
from lmgen.harness.adapter import final_text, vendored
from lmgen.harness.blind import teacher_messages, teacher_tools
from lmgen.providers.base import ChatRequest, request_bytes
from lmgen.providers.codec import ToolNameCodec
from lmgen.providers.pricing import reserve_usd

if TYPE_CHECKING:
    from lmgen.harness.adapter import RenderSpec
    from lmgen.ledger.db import Ledger
    from lmgen.providers.base import ChatResponse, Provider, ProviderProfile, TokenUsage
    from lmgen.schemas.work import RoundCapture, Turn

BeforeSend = Callable[["ProviderProfile"], Awaitable[None]]
THINK_CLOSE = rows.THINK_CLOSE


class Halted(RuntimeError):
    ...


class PrefixMismatch(RuntimeError):
    ...


@dataclass(frozen=True)
class Decision:


    student_text: str
    note: str | None
    call: dict | None
    raw_message: dict | None
    reasoning: str | None
    request_sha256: str | None
    served_model: str | None
    usage: TokenUsage | None
    finish_reason: str | None
    thinking_source: Literal["teacher_inline", "teacher_plan", "student", "none"]
    issues: tuple[str, ...] = ()


class Backend(Protocol):


    turn_gated: bool

    async def decide(self, capture: RoundCapture, prior: Sequence[Turn], *, resample: int) -> Decision: ...


def split_thinking(text: str) -> tuple[str | None, str]:

    head, sep, tail = text.partition(THINK_CLOSE)
    return (head.strip() or None, tail) if sep else (None, text)


async def send(provider: Provider, req: ChatRequest, ledger: Ledger, *, before_send: BeforeSend | None = None
               ) -> ChatResponse:

    if before_send is not None:
        await before_send(provider.profile)
    p = provider.profile
    usd = reserve_usd(p.pricing, request_bytes(req.body(p)), req.max_tokens)
    res = ledger.reserve(req.logical_key, req.attempt_id, p.name, req.sha256(p), usd, req.case)
    return await provider.complete(req, res)


def _executed_before(prior: Sequence[Turn]) -> bool:

    return any(t.result is not None for t in prior)


class TeacherBackend:


    turn_gated = True

    def __init__(self, provider: Provider, effort: str, max_tokens: int,
                 rationale_mode: Literal["inline", "plan_then_call"], suffix: str, tok, ledger: Ledger, attempt_id: str,
                 *, case: str, before_send: BeforeSend | None = None):
        self.provider, self.effort, self.max_tokens, self.mode = provider, effort, max_tokens, rationale_mode
        self.suffix, self.tok, self.ledger, self.attempt_id = suffix, tok, ledger, attempt_id
        self.case, self.before_send = case, before_send

    def _request(self, messages: list[dict], tools: list[dict], tool_choice: str, key: str,
                 codec: ToolNameCodec) -> ChatRequest:
        return ChatRequest(role="solver", messages=tuple(messages), tools=tuple(tools), tool_choice=tool_choice,
                           json_schema=None, effort=self.effort, max_tokens=self.max_tokens, logical_key=key,
                           name_map=codec.name_map(), case=self.case, attempt_id=self.attempt_id)

    async def _send(self, req: ChatRequest) -> ChatResponse:
        return await send(self.provider, req, self.ledger, before_send=self.before_send)


class StudentBackend:


    turn_gated = False


    async def decide(self, capture: RoundCapture, prior: Sequence[Turn], *, resample: int) -> Decision:
        prompt = self.llm.render(capture.messages, capture.tools)
        async with self._serial:
            text = (await asyncio.to_thread(self.llm.generate, [prompt]))[0]
        note, _ = split_thinking(text)
        return Decision(student_text=text, note=note, call=None, raw_message=None, reasoning=None, request_sha256=None,
                        served_model=self.lora, usage=None, finish_reason=None, thinking_source="student")


class ReplayBackend:


    turn_gated = False

    def __init__(self, texts: Sequence[str], expect_sha1: Sequence[str] | None = None):
        if expect_sha1 is not None and len(expect_sha1) != len(texts):
            raise ValueError("expect_sha1 needs one sha1 per text")
        self.texts, self.expect = list(texts), list(expect_sha1) if expect_sha1 is not None else None

    async def decide(self, capture: RoundCapture, prior: Sequence[Turn], *, resample: int) -> Decision:
        i = capture.round
        if i >= len(self.texts):
            raise IndexError(f"replay has {len(self.texts)} texts, round {i} asked")
        if self.expect is not None and capture.prompt_sha1 != self.expect[i]:
            raise PrefixMismatch(f"round {i}: prompt sha1 {capture.prompt_sha1} != recorded {self.expect[i]}")
        note, _ = split_thinking(self.texts[i])
        return Decision(student_text=self.texts[i], note=note, call=None, raw_message=None, reasoning=None,
                        request_sha256=None, served_model=None, usage=None, finish_reason=None,
                        thinking_source="student")


class GoldBackend:


    turn_gated = False

    def __init__(self, calls: Sequence[dict], thinking: Sequence[str | None], *, tok):
        self.calls, self.thinking, self.tok = list(calls), list(thinking), tok

    async def decide(self, capture: RoundCapture, prior: Sequence[Turn], *, resample: int) -> Decision:
        i = capture.round
        call = self.calls[i] if i < len(self.calls) else None
        note = self.thinking[i] if i < len(self.thinking) else None
        content = "" if call else final_text()["done" if self.calls else "no_call"]
        text = rows.render_target(self.tok, capture.messages, capture.tools, content,
                                  [(call["name"], call["arguments"])] if call else None, note)
        return Decision(student_text=text, note=note, call=call, raw_message=None, reasoning=None, request_sha256=None,
                        served_model=None, usage=None, finish_reason=None,
                        thinking_source="teacher_inline" if note else "none")
