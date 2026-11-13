from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Literal
from typing import Protocol

from modules.datagen.contracts.native import canonical_hash

if TYPE_CHECKING:
    from modules.datagen.runtime.providers.base import TokenUsage

Track = Literal["text", "asr"]
Behaviour = Literal[
    "act", "read_only", "ask", "empty"
]
CaseKind = Literal["c1", "c2", "c3", "c4", "c5"]
ASK_TOOL = "sys.ask_missing_info"
DEV_SYNTH = "dev_synth"


@dataclass(frozen=True)
class Utterance:
    audio: str
    audio_text: str
    block: str | None = None
    history_blocks: tuple[str | None, ...] = ()


@dataclass(frozen=True)
class PublicSession:


    case_id: str
    context: dict
    catalog: dict
    history: tuple[
        dict, ...
    ]
    utterance: Utterance

    def to_item(self) -> dict:

        return {
            "id": self.case_id,
            "audio": self.utterance.audio,
            "audio_text": self.utterance.audio_text,
            "context": self.context,
            "history": list(self.history),
        }

    def texts(self, track: Track) -> dict[str, str]:

        user_turns = [
            (t["audio"], t.get("audio_text", ""))
            for t in self.history
            if t.get("role") == "user"
        ]
        if track == "asr":
            if self.utterance.block is None:
                raise ValueError(
                    f"{self.case_id}: asr track needs a <user_speech> block"
                )
            if len(self.utterance.history_blocks) != len(user_turns):
                raise ValueError(
                    f"{self.case_id}: {len(user_turns)} history user turns, "
                    f"{len(self.utterance.history_blocks)} blocks"
                )
            out = {
                a: b
                for (a, _), b in zip(user_turns, self.utterance.history_blocks)
                if b is not None
            }
            return {**out, self.utterance.audio: self.utterance.block}
        from modules.agent.v75.spoken import to_spoken

        out = {a: to_spoken(t) for a, t in user_turns}
        return {**out, self.utterance.audio: to_spoken(self.utterance.audio_text)}


@dataclass(frozen=True)
class Gold:
    behaviour: Behaviour
    calls: tuple[dict, ...]
    final_hash: str
    ask_target: tuple[str, str] | None
    read_cover: tuple[dict, ...] = ()
    expected_diff: dict | None = None
    provenance: dict[str, str] | None = None


@dataclass(frozen=True)
class Lineage:
    source_ids: tuple[str, ...]
    apps: tuple[str, ...]
    parent_case: str | None
    world_id: str | None
    app_family: str | None


@dataclass(frozen=True)
class EnvSpec:
    kind: Literal["train", "synth", "alias"]
    train_id: str | None = None
    world_sha: str | None = None
    rename_sha: str | None = None
    installed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    kind: CaseKind
    lineage: Lineage
    public: PublicSession
    gold: Gold
    env: EnvSpec
    author_sha: (
        str | None
    )
    tags: frozenset[str] = frozenset()

    def case_hash(self) -> str:

        return canonical_hash(dataclasses.asdict(self))


class LiveEnv(Protocol):


    def validate(
        self, name: str, arguments: dict | None = None
    ) -> dict: ...
    def call(self, name: str, arguments: dict | None = None) -> dict: ...
    def get_tool_calls(self) -> list[dict]: ...
    def get_state_hash(self) -> str: ...


@dataclass(frozen=True)
class RoundCapture:


    round: int
    messages: list[dict]
    tools: list[dict]
    prompt_sha1: str


@dataclass(frozen=True)
class Turn:
    round: int
    capture_sha1: str
    request_sha256: str | None
    raw_message: (
        dict | None
    )
    reasoning: str | None
    note: str | None
    thinking_source: Literal["teacher_inline", "teacher_plan", "teacher_native", "student", "none"]
    call: dict | None
    student_text: str
    validate: dict | None
    result: dict | None
    resample_reasons: tuple[str, ...]
    served_model: str | None
    usage: TokenUsage | None
    finish_reason: str | None
    mask_thinking: bool | None = None
