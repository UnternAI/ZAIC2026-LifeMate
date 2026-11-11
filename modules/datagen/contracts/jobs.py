from __future__ import annotations
from decimal import Decimal
from typing import Annotated
from typing import Literal
from pydantic import Field
from pydantic import JsonValue
from pydantic import model_validator
from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import Digest
from modules.datagen.contracts.core import Nonempty
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.runtime.profiles import DigestContract
from modules.datagen.runtime.profiles import Role
from modules.datagen.contracts.registry import RegistryRecipeIdentity

JobType = Literal["teacher_step", "utterance_writer", "diagnostic"]
Conditioning = Literal["blind_prefix", "gold_conditioned", "repaired", "unknown"]
JobProtocol = Literal["native_tool", "structured_json", "raw_text"]
Positive = Annotated[int, Field(gt=0, strict=True)]


class NativeFunctionGen(Contract):
    name: Nonempty
    arguments: str


class NativeToolCallGen(Contract):
    id: Nonempty
    type: Literal["function"]
    function: NativeFunctionGen


class NativeTeacherGen(Contract):


    content: str | None
    reasoning_content: str | None
    tool_calls: tuple[NativeToolCallGen, ...]


class UtteranceGen(Contract):
    utterance: Nonempty


class UtteranceTextGen(Contract):
    content: Nonempty


class UtteranceTripletGen(Contract):
    chung: Nonempty
    a: Nonempty
    b: Nonempty


class JobPacket(DigestContract):
    schema_version: Literal["3"] = "3"
    job_id: Nonempty
    job_type: JobType
    role: Role
    protocol: JobProtocol
    conditioning: Conditioning
    source_manifest_hash: Digest
    conditioning_hash: Digest
    catalog: tuple[dict[str, JsonValue], ...] = ()
    history: tuple[dict[str, JsonValue], ...] = ()
    messages: Annotated[tuple[dict[str, JsonValue], ...], Field(min_length=1)]
    tools: tuple[dict[str, JsonValue], ...] = ()
    checker_id: Nonempty
    checker_hash: Digest
    expected_contract_hash: Digest
    arm_id: Nonempty = "default"
    chain_group_id: Nonempty | None = None
    step_index: Annotated[int, Field(ge=0, strict=True)] | None = None
    replicate: Annotated[int, Field(ge=0, strict=True)] = 0

    @model_validator(mode="after")
    def valid_surface(self):
        if (self.chain_group_id is None) != (self.step_index is None):
            raise ValueError("chain group and step index must be supplied together")
        if self.role not in {Role.AUTHOR, Role.SOLVER}:
            raise ValueError("candidate jobs require author or solver role")
        if self.job_type == "utterance_writer" and (
            self.role != Role.AUTHOR
            or self.protocol not in {"structured_json", "raw_text"}
        ):
            raise ValueError("writer requires structured author generation")
        if self.protocol == "native_tool" and not self.tools:
            raise ValueError("native tool protocol requires supplied tools")
        if self.protocol != "native_tool" and self.tools:
            raise ValueError("structured JSON cannot silently send native tools")
        for message in self.messages:
            if message.get("role") not in {"system", "user", "assistant", "tool"}:
                raise ValueError("unsupported supplied message role")
        return self

    def request_bytes(self) -> bytes:
        from modules.datagen.contracts.core import canonical_bytes

        return canonical_bytes(self)


class JobPolicy(DigestContract):
    schema_version: Literal["3"] = "3"
    max_attempts: Positive = 1
    fixed_draws: Positive = 1
    selection: Literal["all", "first_passing"] = "all"
    index_origin: Literal[0, 1] = 0
    history_mode: Literal["supplied", "selected_prior_complete_action"] = "supplied"

    @model_validator(mode="after")
    def bounded_draws(self):
        if self.fixed_draws > self.max_attempts:
            raise ValueError("fixed draws exceed attempt bound")
        return self


class JobProfileAssignment(Contract):
    role: Role
    arm_id: Nonempty
    profile_id: Nonempty


class JobRunPlan(DigestContract):
    schema_version: Literal["3"] = "3"
    plan_type: Literal["job"] = "job"
    run_id: Nonempty
    recipe: RegistryRecipeIdentity
    planned_slot_ids: Annotated[tuple[Nonempty, ...], Field(min_length=1)]
    job_type: JobType
    policy: JobPolicy
    max_jobs: Positive
    deployment_max_jobs: Positive
    deployment_policy_hash: Digest
    profile_assignments: tuple[JobProfileAssignment, ...] = ()
    request_ceiling: Positive
    token_ceiling: Positive
    cost_ceiling_usd: Annotated[Decimal, Field(gt=0)]
    concurrency: Annotated[int, Field(ge=1, le=2, strict=True)] = 1
    dry_run: bool = True

    @model_validator(mode="after")
    def bounded_jobs(self):
        identities = [(a.role, a.arm_id) for a in self.profile_assignments]
        if len(set(identities)) != len(identities):
            raise ValueError("duplicate job role/arm profile assignment")
        if (
            len(set(self.planned_slot_ids)) != len(self.planned_slot_ids)
            or len(self.planned_slot_ids) > self.max_jobs
            or self.max_jobs > self.deployment_max_jobs
        ):
            raise ValueError(
                "jobs exceed explicit deployment/manifest bounds or duplicate identity"
            )
        return self


class JobCandidateRecord(Contract):
    schema_version: Literal["3"] = "3"
    record_type: Literal["job_candidate"] = "job_candidate"
    stage: Literal["candidate"] = "candidate"
    run_id: Nonempty
    job_id: Nonempty
    attempt_id: Nonempty
    job_type: JobType
    arm_id: Nonempty = "default"
    draw_index: Annotated[int, Field(ge=0, strict=True)] = 0
    disposition: Literal["kept", "rejected", "blocked_infra", "unsent"]
    conditioning: Conditioning
    conditioning_hash: Digest
    recipe_hash: Digest
    packet_hash: Digest
    source_manifest_hash: Digest
    checker_id: Nonempty
    checker_hash: Digest
    checker_input_hash: Digest
    checker_evidence_refs: tuple[ArtifactRef, ...]
    raw_response_refs: tuple[ArtifactRef, ...]
    dispatch_ids: tuple[Nonempty, ...]
    parsed_output: dict[str, JsonValue] | None
    reason_codes: Annotated[tuple[Nonempty, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def evidence_before_keeping(self):
        if self.disposition == "kept" and (
            not self.raw_response_refs
            or not self.dispatch_ids
            or not self.checker_evidence_refs
            or self.parsed_output is None
        ):
            raise ValueError(
                "kept candidate requires raw dispatch and checker evidence"
            )
        return self

    def identity(self) -> str:
        return "job_candidate:" + canonical_hash(
            {
                "run": self.run_id,
                "job": self.job_id,
                "attempt": self.attempt_id,
                "arm": self.arm_id,
                "draw": self.draw_index,
            }
        )
