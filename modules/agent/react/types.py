"""Typed vocabulary shared by every part of the ReAct engine.

The engine is version-agnostic: anything the model was trained on (prompt layout, tool list, output syntax, result encoding)
lives behind `Contract`; the engine only drives think -> act -> observe and enforces limits.
"""
from __future__ import annotations

import enum
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, NamedTuple, Protocol, Sequence

Message = dict[str, Any]
ToolSpec = dict[str, Any]
Sample = dict[str, Any]
ASK_TOOL = "sys.ask_missing_info"


class ToolCall(NamedTuple):
    name: str
    arguments: dict[str, Any]

    def key(self) -> str:
        """Identity of a call for read de-duplication (argument order does not matter)."""
        return self.name + json.dumps(self.arguments, sort_keys=True, ensure_ascii=False)


@dataclass(frozen=True)
class Step:
    """One parsed LLM output. `thinking` is None when the output carried no closed thinking block."""
    thinking: str | None
    calls: tuple[ToolCall, ...]
    content: str


class StopReason(str, enum.Enum):
    ANSWERED = "answered"
    ASKED = "asked"
    MAX_ROUNDS = "max_rounds"
    MAX_CALLS = "max_calls"
    SCHEMA_ERRORS = "schema_errors"
    DEADLINE = "deadline"
    TOKEN_CAP = "token_cap"
    CONTEXT = "context"
    ERROR = "error"


@dataclass
class Episode:
    """Mutable state of one sample. The ToolEnv is owned by the pipeline and only borrowed here."""
    item: Sample
    env: Any
    query: str
    texts: dict[str, str]
    allowed: list[str]
    messages: list[Message] = field(default_factory=list)
    done: bool = False
    stop_reason: StopReason | None = None
    rounds: int = 0
    n_calls: int = 0
    schema_errors: int = 0
    internal_calls: dict[str, int] = field(default_factory=dict)
    seen: dict[str, Any] = field(default_factory=dict)
    hint_state: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    level: int = 0
    prompt_tokens: int = 0
    decoded_tokens: int = 0
    generated_tokens: int = 0
    capped: bool = False
    date_blocked: bool = False
    number_blocked: bool = False
    read_retries: int = 0
    read_rewrites: int = 0
    node_s: dict[str, float] = field(default_factory=dict)
    trace_rounds: list[dict] = field(default_factory=list)

    def finish(self, reason: StopReason, error: str | None = None) -> None:
        self.done, self.stop_reason = True, reason
        if error is not None:
            self.error = error

    @property
    def n_verify(self) -> int:
        return self.internal_calls.get("speech.verify", 0)

    @property
    def stop(self) -> str | None:
        return self.stop_reason.value if self.stop_reason in (StopReason.DEADLINE, StopReason.TOKEN_CAP) else None


InternalTool = Callable[[Episode, dict], Any]
"""Harness-run tool: (episode, arguments) -> result. Never validated against or sent to the ToolEnv, not counted in n_calls."""


class LLM(Protocol):

    def render(self, messages: list[Message], tools: list[ToolSpec]) -> str: ...
    def count_tokens(self, text: str) -> int: ...
    def generate(self, prompts: list[str], episodes: Sequence[Episode] | None = None) -> list[str]: ...


class ToolEnv(Protocol):
    def validate(self, name: str, arguments: dict) -> dict: ...
    def call(self, name: str, arguments: dict) -> Any: ...


class Contract(Protocol):
    """What a checkpoint was trained on. Changing any output of these methods requires matching SFT data."""
    max_level: int

    def allowed_tools(self, item: Sample) -> list[str]: ...
    def internal_tools(self) -> Mapping[str, InternalTool]: ...
    def messages(self, ep: Episode, level: int) -> list[Message]: ...
    def tools(self, ep: Episode, level: int) -> list[ToolSpec]: ...
    def parse(self, output: str) -> Step: ...
    def assistant_message(self, step: Step) -> Message: ...
    def observation(self, result: Any) -> str: ...


class SpeechSource(Protocol):
    """Inference-visible sample -> {audio path: speech text} for the final request and every user turn in history."""

    def __call__(self, item: Sample) -> dict[str, str]: ...
