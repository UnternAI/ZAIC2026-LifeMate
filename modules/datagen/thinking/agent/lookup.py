from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from copy import deepcopy
import json
import re
from typing import TYPE_CHECKING, Literal
import unicodedata

from modules.datagen.models import Contract

if TYPE_CHECKING:
    from lmgen.harness.backends import Backend, Decision
    from lmgen.schemas.work import RoundCapture, Turn


def lookup_retry_suffix(base: str, candidate: dict) -> str:

    return f"{base}\n\n{LOOKUP_RETRY_REMINDER}" + json.dumps(candidate, ensure_ascii=False, separators=(",", ":"))


class LookupRetryUnavailable(Exception):
    ...


class LookupRetryTrace(Contract):
    round_index: int
    prefix_sha1: str
    outcome: Literal["accepted", "fallback", "unavailable"]
    original_request_sha256: str | None
    selected_request_sha256: str | None


def _normal_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def _contains_span(text: str, span: str) -> bool:
    return any(re.search(r"(?<!\w)" + re.escape(span) + r"(?!\w)", _normal_text(line)) is not None
               for line in text.splitlines())


class LookupRetryBackend:


    def __init__(
        self, solver: Backend, retry: Callable[..., Awaitable[Decision]], *, tools: Mapping[str, dict], ask_tool: str,
        record: Callable[[LookupRetryTrace], None] | None = None,
    ):
        self.turn_gated = solver.turn_gated
        self._solver = solver
        self._retry = retry
        self._tools = tools
        self._ask_tool = ask_tool
        self._record = record
        self._used = False

    async def decide(self, capture: RoundCapture, prior: Sequence[Turn], *, resample: int) -> Decision:
        ask = await self._solver.decide(capture, prior, resample=resample)
        if self._used or ask.finish_reason not in ("stop", "tool_calls"):
            return ask
        candidate = lookup_retry_call(capture, prior, ask, self._tools, ask_tool=self._ask_tool)
        if candidate is None:
            return ask
        self._used = True
        selected, outcome = ask, "fallback"
        try:
            attempt = await self._retry(capture, prior, deepcopy(candidate), resample=resample)
        except LookupRetryUnavailable:
            outcome = "unavailable"
        else:
            if (attempt.call == candidate and not attempt.issues and attempt.finish_reason in ("stop", "tool_calls")
                    and not any(marker in (attempt.note or "") for marker in _CONTROL_MARKUP)
                    and attempt.request_sha256 and attempt.request_sha256 != ask.request_sha256):
                selected, outcome = attempt, "accepted"
        if self._record is not None:
            self._record(LookupRetryTrace(
                round_index=capture.round, prefix_sha1=capture.prompt_sha1, outcome=outcome,
                original_request_sha256=ask.request_sha256, selected_request_sha256=selected.request_sha256,
            ))
        return selected
