from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import JsonValue
from pydantic import model_serializer
from pydantic import model_validator

from modules.datagen.contracts.native import Contract
from modules.datagen.contracts.episodes.work import Behaviour
from modules.datagen.contracts.episodes.work import CaseKind
from modules.datagen.contracts.episodes.work import Track

Source = Literal["c1_blind", "c2_synth", "c3_rename", "c4_recover", "c5_rft"]
StepKind = Literal["call", "ask", "stop", "no_call"]
ThinkingSource = Literal["teacher_inline", "teacher_plan", "teacher_native", "student"]


def to_jsonl(model: BaseModel) -> str:

    return json.dumps(model.model_dump(mode="json", by_alias=True), ensure_ascii=False)


class PlanRowRecord(Contract):


    plan_id: str
    case: CaseKind
    cell_key: str | None
    source_ref: str
    tracks: tuple[Track, ...]
    seed: int
    priority: int = 0


class AttemptRow(Contract):


    attempt_id: str
    plan_id: str
    case: CaseKind
    track: Track
    rung: int
    k: int
    role: Literal["solver", "student", "rescue", "audit", "replay"]
    profile: str
    terminal: str
    final_hash: str


class SFTRow(Contract):


    id: str
    segments: tuple[tuple[str, Literal[0, 1]], ...]

    @model_validator(mode="after")
    def _segments(self) -> SFTRow:
        if len(self.segments) < 2 or self.segments[0][1] != 0:
            raise ValueError(
                "segment 0 must be the untrained prompt followed by at least one more segment"
            )
        if not any(flag == 1 for _, flag in self.segments):
            raise ValueError("at least one segment must be trained")
        return self


class TeacherMeta(Contract):
    profile: str
    served_model: str
    fingerprint: str | None = None
    effort: str


class LineageMeta(Contract):
    source_ids: tuple[str, ...] = ()
    apps: tuple[str, ...] = ()
    app_family: str | None = None
    world_id: str | None = None


class AsrTurnCase(Contract):


    turn: str
    assigned: str | None
    assigned_kind: str | None
    realised: str
    kind: str | None
    tries: int
    fallback: bool
    released: bool = False


class RowMeta(Contract):


    id: str
    source: Source
    track: Track
    case_id: str
    plan_id: str
    attempt_id: str
    step_index: int
    step_kind: StepKind
    behaviour: Behaviour
    thinking_source: ThinkingSource
    teacher: TeacherMeta | None = None
    tokens: int
    recipe: str
    renderer: str
    hard: bool = False
    lineage: LineageMeta
    asr_cases: tuple[AsrTurnCase, ...] | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_asr_cases(self, handler):

        out = handler(self)
        if isinstance(out, dict) and out.get("asr_cases") is None:
            out.pop("asr_cases", None)
        return out


class SessionRow(Contract):


    model_config = ConfigDict(populate_by_name=True)

    id: str
    audio: str
    audio_text: str
    context: dict[str, JsonValue]
    history: tuple[dict[str, JsonValue], ...]
    label: dict[str, JsonValue]
    env: dict[str, JsonValue] | None = Field(default=None, alias="_env")
    meta: dict[str, JsonValue] = Field(alias="_meta")
    asr_text: str | None = None


class DPOPair(Contract):


    model_config = ConfigDict(populate_by_name=True)

    id: str
    case_id: str
    klass: str = Field(alias="class")
    prompt: str
    chosen: str
    rejected: str


class RunManifest(Contract):


    recipe: dict[str, JsonValue]
    recipe_digest: str
    pins: dict[str, JsonValue]
    probes: dict[str, JsonValue] = {}
    created_utc: str
    diagnostic_identity: dict[str, JsonValue] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
