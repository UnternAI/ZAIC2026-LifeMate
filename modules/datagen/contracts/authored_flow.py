from __future__ import annotations

import hashlib
import json
import re
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel, model_validator


def digest(value: Any) -> str:
    data = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class SlotDraftGen(RootModel[dict[str, Any]]):
    @model_validator(mode="after")
    def pair_or_skip(self):
        d = self.root
        if set(d) == {"skip"} and isinstance(d["skip"], str) and re.match(r"[^:]+:\s*\S", d["skip"]):
            return self
        names = set(d) - {"notes"}
        flows = [k for k in names if re.fullmatch(r"flows/w[01]\.b\d+\.json", k)]
        if len(flows) != 1 or names != {flows[0], flows[0].replace("flows/", "scenarios/", 1)}:
            raise ValueError("answer requires exactly the matching flow/scenario pair, or skip")
        if not all(isinstance(d[k], dict) for k in names) or ("notes" in d and not isinstance(d["notes"], str)):
            raise ValueError("file bodies must be objects; notes must be text")
        return self

    @classmethod
    def model_json_schema(cls, **kwargs):


        schema = super().model_json_schema(**kwargs)
        schema.update(description="Matching flows/<slot>.json and scenarios/<slot>.json objects, optional notes; or skip with blocker: why")
        schema["patternProperties"] = {r"^(flows|scenarios)/w[01]\.b\d+\.json$": {"type": "object"}}
        schema["properties"] = {"skip": {"type": "string"}, "notes": {"type": "string"}}
        schema["additionalProperties"] = False
        return schema


class BlindCallGen(Contract):
    tool: str
    args: dict[str, Any]


class BlindPlanGen(Contract):
    calls: list[BlindCallGen]
    ask: str | None
    doubts: list[str]


class BlockerGen(Contract):
    kind: str
    class_: Literal["label", "wording"] = Field(alias="class")
    detail: str
    competing_reading: str | None = None
    fix: str | None = None


class VerdictGen(Contract):
    verdict: Literal["pass", "flag"]
    blockers: list[BlockerGen]
    note: str
    recomputed: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def consistent(self):
        if self.verdict == "pass" and self.blockers:
            raise ValueError("a pass cannot carry blockers")
        return self


def response_format(model: type[BaseModel]) -> dict:
    return {"type": "json_schema", "json_schema": {"name": model.__name__, "schema": model.model_json_schema()}}


def field_guide(model: type[BaseModel]) -> str:
    return json.dumps(model.model_json_schema(), ensure_ascii=False)


class SlotJob(Contract):
    root: str
    family: str
    version: int
    slot: str = Field(pattern=r"^w[01]\.b\d+$")
    table: str
    kind: str = "authored"
    cell: dict[str, Any] = Field(default_factory=dict)
    plan_sha: str
    pin: str
    dev: bool = False

    def op_key(self, role: str, round: int) -> str:
        return digest([self.root, self.family, self.version, self.slot, role, round])


class SlotVersion(Contract):
    job: SlotJob
    n: int = Field(ge=0)
    origin: Literal["author", "repair_check", "repair_gates", "repair_review", "repair_from_solve"]
    flow_sha: str
    scenario_sha: str


class CheckResult(Contract):
    rc: int
    stage: str | None = None
    issues: list[dict[str, Any]] = Field(default_factory=list)
    slot_report_sha: str | None = None
    report: dict[str, Any] = Field(default_factory=dict)


class GateResult(Contract):
    name: str
    status: Literal["pass", "fail", "unknown"]
    reasons: list[str]
    input_sha: str
    checker_version: str
    evidence: list[str]

    @model_validator(mode="after")
    def evidenced(self):
        if self.status == "pass" and not (self.input_sha and self.checker_version and self.evidence):
            raise ValueError("pass requires input, checker and evidence")
        return self


def gates_pass(required: set[str], gates: list[GateResult]) -> bool:
    by_name = {g.name: g for g in gates}
    return bool(required) and all(n in by_name and by_name[n].status == "pass" for n in required)


class ReviewRound(Contract):
    judge: str
    model: str
    round: int
    blind: BlindPlanGen
    verdict: VerdictGen
    usage: dict[str, Any] = Field(default_factory=dict)


class Disposition(StrEnum):
    approved = "approved"
    dropped = "dropped"
    skipped_by_plan = "skipped_by_plan"
    blocked_infra = "blocked_infra"
    unsent = "unsent"


class SlotState(Contract):
    job: SlotJob
    versions: list[SlotVersion] = Field(default_factory=list)
    check: CheckResult | None = None
    gates: list[GateResult] = Field(default_factory=list)
    reviews: list[ReviewRound] = Field(default_factory=list)
    repairs_used: dict[str, int] = Field(default_factory=lambda: {"check": 0, "gates": 0, "review": 0})
    disposition: Disposition | None = None
    reason: str = ""
    messages: list[dict[str, Any]] = Field(default_factory=list)
    draft: dict[str, Any] | None = None
    pending: Literal["check", "gates", "review"] | None = None
    trace: list[str] = Field(default_factory=list)


class Persisted(Contract):
    schema_version: Literal["authored_flow.v1"] = "authored_flow.v1"


class AgentCallRecord(Persisted):
    op_key: str
    provider: str = "qwencloud"
    model: str
    role: Literal["author", "repair", "blind", "judge"]
    key_id: str
    request_sha: str
    response_sha: str | None = None
    usage: dict[str, Any] = Field(default_factory=dict)
    cost_usd: float | None = None
    started: float
    finished: float | None = None
    seconds: float = 0
    status: Literal["sent", "ok", "blocked_infra"]


class SlotRecord(Persisted):
    job: SlotJob
    final_version: SlotVersion | None
    gates: list[GateResult]
    reviews: list[ReviewRound]
    disposition: Disposition
    reason: str


class SealLine(Persisted):
    family: str
    version: int
    pin: str
    slots: list[str]
    sealed_at: str
    manifest_sha256: str
    pack: str

    def wire_line(self) -> str:

        return json.dumps(self.model_dump(exclude={"schema_version"}), ensure_ascii=False) + "\n"
