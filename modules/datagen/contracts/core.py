from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from typing import Annotated
from typing import Generic
from typing import Literal
from typing import TYPE_CHECKING
from typing import TypeVar

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import JsonValue
from pydantic import TypeAdapter
from pydantic import model_validator

if TYPE_CHECKING:
    from modules.datagen.contracts.registry import ProfiledAgentCallRecord
    from modules.datagen.contracts.registry import StudentCaptureRecord

Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Nonempty = Annotated[str, Field(min_length=1)]
Delivery = Literal[
    "reserved",
    "dispatch_started",
    "response_captured",
    "confirmed_not_sent",
    "delivery_unknown",
]
Behaviour = Literal["act", "ask", "empty"]
T = TypeVar("T", bound=BaseModel)


class Contract(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        ser_json_bytes="base64",
        val_json_bytes="base64",
    )


def canonical_bytes(value: object) -> bytes:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_hash(value: object) -> str:

    return hashlib.sha256(
        value if isinstance(value, bytes) else canonical_bytes(value)
    ).hexdigest()


def provider_schema(model: type[BaseModel]) -> dict:
    return model.model_json_schema(mode="validation")


def render_field_spec(model: type[BaseModel]) -> str:

    return json.dumps(
        provider_schema(model), indent=2, ensure_ascii=False, sort_keys=True
    )


def render_example(instance: BaseModel) -> str:

    validated = type(instance).model_validate(instance.model_dump(mode="python"))
    return validated.model_dump_json(indent=2)


class ArtifactRef(Contract):
    sha256: Digest
    uri: Nonempty
    size_bytes: Annotated[int, Field(ge=0)]


class ToolCall(Contract):
    name: Nonempty = Field(description="Exact tool name from the visible catalog")
    arguments: dict[str, JsonValue] = Field(
        description="Arguments supported by visible evidence"
    )


class CaseDraftGen(Contract):
    request: Nonempty = Field(description="Invented user request")
    context: dict[str, JsonValue] = Field(
        description="User-visible time, location and profile"
    )
    catalog: tuple[dict[str, JsonValue], ...] = Field(
        description="Invented app/tool schemas"
    )
    world: dict[str, JsonValue] = Field(
        description="Own-created synthetic initial world"
    )
    reference_calls: tuple[ToolCall, ...] = Field(
        description="Candidate reference for independent evaluation"
    )
    expected_behaviour: Behaviour
    author_notes: str


class DecisionGen(Contract):
    kind: Literal["act", "ask", "empty", "stop"] = Field(
        description="One visible decision"
    )
    reasoning: str = Field(
        description="Solver-supplied reasoning captured before execution"
    )
    call: ToolCall | None = Field(
        description="Exactly one call for act/ask, otherwise null"
    )
    reply: str = Field(
        default="",
        description="Original user-facing assistant content, separate from reasoning; nonempty for stop/empty rendering",
    )

    @model_validator(mode="after")
    def call_matches_kind(self):
        if (self.kind in {"act", "ask"}) != (self.call is not None):
            raise ValueError("act/ask requires one call; empty/stop requires no call")
        return self


class SemanticVerdictGen(Contract):
    status: Literal["pass", "fail", "unknown"]
    reason_codes: Annotated[tuple[Nonempty, ...], Field(min_length=1)]
    observed: Nonempty
    expected: Nonempty
    evidence_refs: tuple[ArtifactRef, ...]


class FeedbackGen(Contract):
    criterion: Nonempty
    observed: Nonempty
    expected: Nonempty
    evidence_refs: Annotated[tuple[ArtifactRef, ...], Field(min_length=1)]
    origin: Literal["case", "solver", "reviewer", "renderer", "transport", "curriculum"]
    allowed_changes: tuple[Nonempty, ...]
    required_retests: Annotated[tuple[Nonempty, ...], Field(min_length=1)]


class IntentContract(Contract):
    intent_id: Nonempty
    request_hash: Digest
    goals: Annotated[tuple[Nonempty, ...], Field(min_length=1)]
    constraints: dict[str, JsonValue]
    allowed_repairs: tuple[Nonempty, ...]
    invariants: Annotated[tuple[Nonempty, ...], Field(min_length=1)]


class TwinContract(Contract):
    pair_id: Nonempty
    shared_request_hash: Digest
    shared_context_hash: Digest
    shared_catalog_hash: Digest
    shared_schema_hash: Digest
    half_behaviours: dict[str, Behaviour]
    permitted_world_paths: tuple[Nonempty, ...]
    invariant_hash: Digest


class CaseVersion(Contract):
    slot_id: Nonempty
    family_id: Nonempty
    lineage_component_id: Nonempty
    case_version: Annotated[int, Field(ge=1)]
    source_ids: tuple[Nonempty, ...]
    source_kind: Literal["invented", "train_asr", "train_clean", "imported"]
    request: Nonempty
    context: dict[str, JsonValue]
    catalog: tuple[dict[str, JsonValue], ...]
    history: tuple[dict[str, JsonValue], ...]
    history_projection_refs: tuple[ArtifactRef, ...] = ()

    catalog_order_ref: ArtifactRef | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    synthetic_apps: tuple[dict[str, JsonValue], ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    initial_world: dict[str, JsonValue]
    reference_calls: tuple[ToolCall, ...]
    expected_behaviour: Behaviour
    expected_terminal: dict[str, JsonValue]
    intent: IntentContract
    twin: TwinContract | None = None
    author_notes: str = ""
    recipe_hash: Digest

    @model_validator(mode="after")
    def executable_synthetic_specs(self):
        if self.synthetic_apps:
            from modules.datagen.world.appspec import AppSpec

            apps = tuple(AppSpec.model_validate(app) for app in self.synthetic_apps)
            if self.source_kind != "invented" or len({a.id for a in apps}) != len(apps):
                raise ValueError(
                    "unique executable app specs require an invented source"
                )
            ordinary = tuple(app for app in self.catalog if app.get("id") != "sys")
            system = tuple(app for app in self.catalog if app.get("id") == "sys")
            if len(system) > 1 or any(
                len(app.get("tools", ())) != 1
                or app["tools"][0].get("name") != "sys.ask_missing_info"
                for app in system
            ):
                raise ValueError(
                    "only the declared built-in ask tool may accompany compiled apps"
                )
            if canonical_hash(ordinary) != canonical_hash(
                tuple(a.catalog_entry() for a in apps)
            ):
                raise ValueError(
                    "synthetic effects must match the exact visible catalog"
                )
        return self

    @property
    def case_hash(self) -> str:
        return canonical_hash(self)


class VisiblePacket(Contract):
    packet_id: Nonempty
    role: Literal[
        "author",
        "solver",
        "semantic_reviewer",
        "causal_reviewer",
        "feedback",
        "student",
    ]
    request: Nonempty
    context: dict[str, JsonValue]
    catalog: tuple[dict[str, JsonValue], ...]
    history: tuple[dict[str, JsonValue], ...]
    observations: tuple[dict[str, JsonValue], ...]

    def request_bytes(self) -> bytes:

        return canonical_bytes(self.model_dump(mode="json", exclude={"packet_id"}))


class DecisionEvidence(Contract):
    turn_index: Annotated[int, Field(ge=0)]
    decision: DecisionGen
    call_id: Nonempty
    visible_packet_hash: Digest
    decision_ref: ArtifactRef
    observation: dict[str, JsonValue] | None
    observation_ref: ArtifactRef | None
    validation_errors: tuple[Nonempty, ...] = ()


class SolverAttempt(Contract):
    attempt_id: Nonempty
    slot_id: Nonempty
    case_hash: Digest
    recipe_hash: Digest
    environment_id: Nonempty
    initial_packet: VisiblePacket
    decisions: tuple[DecisionEvidence, ...]
    final_state: dict[str, JsonValue] | None
    final_state_hash: Digest | None
    termination: Literal["stop", "ask", "empty", "limit", "infra_error", "running"]
    evidence_refs: tuple[ArtifactRef, ...]


class GateResult(Contract):
    name: Nonempty
    status: Literal["pass", "fail", "unknown"]
    reason_codes: Annotated[tuple[Nonempty, ...], Field(min_length=1)]
    input_hash: Digest
    checker_hash: Digest
    criteria_hash: Digest
    evidence_refs: tuple[ArtifactRef, ...]
    applicability_ref: ArtifactRef | None = None

    @model_validator(mode="after")
    def pass_needs_evidence(self):
        if self.status == "pass" and not self.evidence_refs:
            raise ValueError("a passing gate requires captured evidence")
        return self


class FeedbackIssue(Contract):
    issue_id: Nonempty
    criterion: Nonempty
    observed: Nonempty
    expected: Nonempty
    evidence_refs: Annotated[tuple[ArtifactRef, ...], Field(min_length=1)]
    origin: Literal["case", "solver", "reviewer", "renderer", "transport", "curriculum"]
    owner: Nonempty
    confidence: Annotated[float, Field(ge=0, le=1)]
    allowed_changes: tuple[Nonempty, ...]
    invariants: Annotated[tuple[Nonempty, ...], Field(min_length=1)]
    required_retests: Annotated[tuple[Nonempty, ...], Field(min_length=1)]
    criteria_hash: Digest
    before_gates: tuple[GateResult, ...]
    after_gates: tuple[GateResult, ...] = ()


class DispatchReceipt(Contract):
    dispatch_id: Nonempty
    logical_key: Nonempty
    attempt_id: Nonempty
    recipe_hash: Digest
    request_hash: Digest
    output_schema_hash: Digest
    model: Nonempty
    delivery: Delivery
    reserved_tokens: Annotated[int, Field(gt=0)]
    reserved_input_tokens: Annotated[int, Field(gt=0)]
    reserved_output_tokens: Annotated[int, Field(gt=0)]
    reserved_cost_usd: Annotated[Decimal, Field(gt=0)]
    evidence_refs: tuple[ArtifactRef, ...]
    retry_of: Nonempty | None = None

    @model_validator(mode="after")
    def total_token_reservation(self):
        if (
            self.reserved_input_tokens + self.reserved_output_tokens
            != self.reserved_tokens
        ):
            raise ValueError(
                "total reservation must equal explicit input plus maximum output bounds"
            )
        return self


class CompatibilityRunReceipt(Contract):
    run_id: Nonempty
    mode: Literal["student_reasoning", "base_reasoning", "student_no_prefix"]
    row_hash: Digest
    target_hash: Digest
    model_hash: Digest
    renderer_hash: Digest
    dispatched: bool
    response_complete: bool
    delivery: Delivery
    parse_status: Literal["valid", "invalid", "missing"]
    raw_output: ArtifactRef | None
    supplied_prefix_hash: Digest
    termination: Literal["stop", "length", "error", "empty", "unsent"]
    forced_close: bool
    injected_suffix: str | None
    strict_equal: bool | None
    evidence_refs: tuple[ArtifactRef, ...]

    @property
    def eligible(self) -> bool:
        return (
            self.mode != "student_no_prefix"
            and self.dispatched
            and self.response_complete
            and self.delivery == "response_captured"
            and self.parse_status == "valid"
            and self.raw_output is not None
            and self.raw_output.size_bytes > 0
            and self.termination == "stop"
            and not self.forced_close
            and self.injected_suffix is None
            and self.strict_equal is True
            and bool(self.evidence_refs)
        )


class RecipeIdentity(Contract):
    source_hash: Digest
    catalog_hash: Digest
    runtime_hash: Digest
    schema_hash: Digest
    prompt_hash: Digest
    examples_hash: Digest
    provider: Nonempty
    model: Nonempty
    model_hash: Digest
    parameters: dict[str, JsonValue]
    role_projection_hash: Digest
    gate_hash: Digest
    criteria_hash: Digest
    exclusions_hash: Digest
    lineage_hash: Digest
    tokenizer_hash: Digest
    renderer_hash: Digest
    selection_hash: Digest
    budget_hash: Digest

    def digest(self) -> str:
        return canonical_hash(self)


MAX_PLAN_CONCURRENCY = 1024


class RunPlan(Contract):
    run_id: Nonempty
    recipe: RecipeIdentity
    planned_slot_ids: Annotated[tuple[Nonempty, ...], Field(min_length=1)]
    request_ceiling: Annotated[int, Field(gt=0)]
    token_ceiling: Annotated[int, Field(gt=0)]
    cost_ceiling_usd: Annotated[Decimal, Field(gt=0)]
    max_case_versions: Annotated[int, Field(ge=1, le=2)] = 2
    max_solver_attempts: Annotated[int, Field(ge=1, le=40)] = 40
    max_decisions: Annotated[int, Field(ge=1, le=8)] = 8
    max_audits: Annotated[int, Field(ge=1, le=2)] = 2
    concurrency: Annotated[int, Field(ge=1, le=MAX_PLAN_CONCURRENCY)] = 2
    dry_run: bool = True

    @model_validator(mode="after")
    def unique_bounded_slots(self):
        if (
            len(set(self.planned_slot_ids)) != len(self.planned_slot_ids)
            or len(self.planned_slot_ids) > 40
        ):
            raise ValueError("plan needs unique slots with at most 40 slots")
        return self


class AgentError(Contract):
    type: Literal[
        "transport_error", "provider_error", "parse_error", "incomplete_response"
    ]
    message: Nonempty
    status_code: int | None = None


class Usage(Contract):
    input_tokens: Annotated[int, Field(ge=0)]
    output_tokens: Annotated[int, Field(ge=0)]
    total_tokens: Annotated[int, Field(ge=0)]


class AgentResult(Contract, Generic[T]):
    call_id: Nonempty
    parsed_output: T | None
    raw_response: bytes
    raw_ref: ArtifactRef
    ok: bool
    error: AgentError | None
    delivery: Delivery
    usage: Usage | None
    cost_usd: Annotated[Decimal, Field(ge=0)] | None
    repair_used: Literal[False] = False


class StoredRecord(Contract):
    schema_version: Literal["1"] = "1"


class AgentCallRecord(StoredRecord):
    record_type: Literal["agent_call"] = "agent_call"
    call_id: Nonempty
    dispatch: DispatchReceipt
    raw_response: ArtifactRef
    output_schema_hash: Digest
    parsed_output: dict[str, JsonValue] | None
    error: AgentError | None
    usage: Usage | None
    cost_usd: Annotated[Decimal, Field(ge=0)] | None


class CaseRecord(StoredRecord):
    record_type: Literal["case"] = "case"
    case: CaseVersion


class AttemptRecord(StoredRecord):
    record_type: Literal["attempt"] = "attempt"
    attempt: SolverAttempt


class AuditRecord(StoredRecord):
    record_type: Literal["audit"] = "audit"
    audit_run_id: Nonempty
    case_hash: Digest
    attempt_id: Nonempty
    recipe_hash: Digest
    gates: tuple[GateResult, ...]
    supersedes: Nonempty | None = None


class DispositionRecord(StoredRecord):
    record_type: Literal["disposition"] = "disposition"
    run_id: Nonempty
    slot_id: Nonempty
    recipe_hash: Digest
    disposition: Literal["accepted", "rejected", "blocked_infra", "unsent"]
    case_hash: Digest | None
    attempt_id: Nonempty | None
    reason_codes: Annotated[tuple[Nonempty, ...], Field(min_length=1)]
    evidence_refs: tuple[ArtifactRef, ...]
    supersedes: Nonempty | None = None

    @model_validator(mode="after")
    def accepted_requires_binding(self):
        if self.disposition == "accepted" and (
            not self.case_hash or not self.attempt_id or not self.evidence_refs
        ):
            raise ValueError(
                "accepted disposition requires attempt/case/evidence bindings"
            )
        return self


class ReleaseManifest(StoredRecord):
    record_type: Literal["release"] = "release"
    release_id: Nonempty
    run_id: Nonempty
    recipe_hash: Digest
    selection_hash: Digest
    episode_hashes: Annotated[tuple[Digest, ...], Field(min_length=1)]
    dataset: ArtifactRef
    evidence_refs: Annotated[tuple[ArtifactRef, ...], Field(min_length=1)]
    source_manifest: ArtifactRef
    split_manifest: ArtifactRef
    compatibility_manifest: ArtifactRef
    batch_manifest: ArtifactRef


PersistenceRecord = Annotated[
    AgentCallRecord
    | CaseRecord
    | AttemptRecord
    | AuditRecord
    | DispositionRecord
    | ReleaseManifest,
    Field(discriminator="record_type"),
]
_record_adapter = TypeAdapter(PersistenceRecord)


class _StoredVersionHeader(BaseModel):


    schema_version: Literal["1"]


def parse_record(
    payload: bytes,
) -> PersistenceRecord | ProfiledAgentCallRecord | StudentCaptureRecord:


    from modules.datagen.checks.engine import strict_json

    data = strict_json(payload)
    if isinstance(data, dict) and data.get("schema_version") == "4":
        from modules.datagen.contracts.native_episode import (
            NativeCompletionCaptureRecord,
        )

        return NativeCompletionCaptureRecord.model_validate(data)
    if isinstance(data, dict) and data.get("schema_version") == "3":
        from modules.datagen.contracts.jobs import JobCandidateRecord
        from modules.datagen.contracts.job_runtime import CandidateDispositionRecord

        if data.get("record_type") == "job_candidate":
            return JobCandidateRecord.model_validate(data)
        if data.get("record_type") == "candidate_disposition":
            return CandidateDispositionRecord.model_validate(data)
        raise ValueError("unsupported job persistence record")
    if isinstance(data, dict) and data.get("schema_version") == "2":
        from modules.datagen.contracts.registry import parse_registry_record

        return parse_registry_record(payload)
    _StoredVersionHeader.model_validate(data)
    return _record_adapter.validate_python(data)
