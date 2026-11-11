from __future__ import annotations

from typing import Annotated, Literal
from decimal import Decimal

from pydantic import Field, JsonValue, model_validator

from modules.datagen.contracts.core import (
    AgentError,
    ArtifactRef,
    Contract,
    Digest,
    Nonempty,
    Usage,
    canonical_bytes,
    canonical_hash,
)
from modules.datagen.contracts.registry import RegistryDispatchReceipt, RegistryRunPlan
from modules.datagen.runtime.profiles import DigestContract, Role


class NativeEpisodeFunction(Contract):
    name: Nonempty
    arguments: str


class NativeEpisodeToolCall(Contract):
    id: Nonempty
    type: Literal["function"]
    function: NativeEpisodeFunction


class NativeEpisodeGen(Contract):


    content: str | None
    reasoning_content: str | None
    tool_calls: tuple[NativeEpisodeToolCall, ...]


class NativeEpisodePacket(DigestContract):
    schema_version: Literal["4"] = "4"
    scope: Literal["episode"] = "episode"
    slot_id: Nonempty
    attempt_id: Nonempty
    logical_key: Nonempty
    role: Role
    profile_id: Nonempty
    protocol: Literal["native_tool", "structured_json", "raw_text"]
    source_manifest_hash: Digest
    budget_group: Nonempty = "episode"
    messages: Annotated[tuple[dict[str, JsonValue], ...], Field(min_length=1)]
    tools: tuple[dict[str, JsonValue], ...] = ()
    tool_choice: Literal["auto", "none"] | None = None
    max_output_tokens: Annotated[int, Field(gt=0, strict=True)]
    response_schema: dict[str, JsonValue] | None = None

    @model_validator(mode="after")
    def exact_protocol(self):
        if self.role in {
            Role.STUDENT_REASONING,
            Role.BASE_REASONING,
            Role.STUDENT_NO_PREFIX,
        }:
            raise ValueError(
                "native Chat episodes cannot select a downstream completion role"
            )
        if (self.protocol == "native_tool") != bool(self.tools):
            raise ValueError("native tool protocol and visible tool catalog must agree")
        if self.protocol != "native_tool" and self.tool_choice is not None:
            raise ValueError("tool choice requires the native tool protocol")
        if (self.protocol == "structured_json") != (self.response_schema is not None):
            raise ValueError("structured JSON requires its exact Generation schema")
        if any(
            message.get("role") not in {"system", "user", "assistant", "tool"}
            for message in self.messages
        ):
            raise ValueError("unsupported visible message role")
        return self

    def request_bytes(self) -> bytes:
        return canonical_bytes(self)


class NativeEpisodeProfileAssignment(Contract):
    role: Role
    profile_id: Nonempty


class NativeCompletionPacket(DigestContract):


    schema_version: Literal["4"] = "4"
    scope: Literal["episode_completion"] = "episode_completion"
    slot_id: Nonempty
    attempt_id: Nonempty
    logical_key: Nonempty
    role: Literal[Role.STUDENT_NO_PREFIX] = Role.STUDENT_NO_PREFIX
    profile_id: Nonempty
    source_manifest_hash: Digest
    budget_group: Nonempty
    phase: Literal["thinking", "action"]
    prompt: Nonempty
    max_output_tokens: Annotated[int, Field(gt=0, strict=True)]
    renderer_hash: Digest
    tokenizer_hash: Digest
    prior_capture_id: Nonempty | None = None
    forced_close: bool = False

    @model_validator(mode="after")
    def causal_phase(self):
        if (self.phase == "action") != (self.prior_capture_id is not None):
            raise ValueError(
                "action completion requires its preceding thinking capture"
            )
        if self.phase == "thinking" and self.forced_close:
            raise ValueError("initial thinking cannot claim an inserted close")
        return self

    def request_bytes(self):
        return canonical_bytes(self)


class NativeCompletionCaptureRecord(Contract):
    schema_version: Literal["4"] = "4"
    record_type: Literal["native_completion_capture"] = "native_completion_capture"
    capture_id: Nonempty
    dispatch: RegistryDispatchReceipt
    prepared_request: ArtifactRef
    raw_response: ArtifactRef
    continuation: ArtifactRef | None
    observed_model: Nonempty | None
    termination: Literal["stop", "length", "error", "empty"]
    error: AgentError | None
    usage: Usage | None
    cost_usd: Annotated[Decimal, Field(ge=0)] | None

    @model_validator(mode="after")
    def native_capture_identity(self):
        if (
            self.capture_id != self.dispatch.dispatch_id
            or self.dispatch.role != Role.STUDENT_NO_PREFIX
            or self.prepared_request.sha256 != self.dispatch.prepared_request_hash
        ):
            raise ValueError("native completion capture differs from its dispatch")
        return self


def parse_native_packet(payload: bytes):
    from modules.datagen.checks.engine import strict_json

    value = strict_json(payload)
    model = (
        NativeCompletionPacket
        if isinstance(value, dict) and value.get("scope") == "episode_completion"
        else NativeEpisodePacket
    )
    return model.model_validate(value)


class NativeEpisodeRunPlan(RegistryRunPlan):


    schema_version: Literal["4"] = "4"
    plan_type: Literal["native_episode"] = "native_episode"
    purpose: Literal["diagnostic", "generation"] = "diagnostic"
    per_group_cost_usd: dict[Nonempty, Annotated[Decimal, Field(ge=0)]] = Field(
        default_factory=dict
    )
    profile_assignments: Annotated[
        tuple[NativeEpisodeProfileAssignment, ...], Field(min_length=1)
    ]

    @model_validator(mode="after")
    def unique_native_assignments(self):
        keys = [
            (assignment.role, assignment.profile_id)
            for assignment in self.profile_assignments
        ]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate native episode role/profile assignment")
        return self


NATIVE_EPISODE_PROTOCOL_HASH = canonical_hash(
    {
        "version": "native_episode.v4",
        "packet": NativeEpisodePacket.model_json_schema(),
        "generation": NativeEpisodeGen.model_json_schema(),
        "completion_packet": NativeCompletionPacket.model_json_schema(),
        "completion_capture": NativeCompletionCaptureRecord.model_json_schema(),
    }
)
