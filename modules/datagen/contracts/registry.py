from __future__ import annotations

from typing import Annotated
from typing import Literal
from typing import Protocol
from decimal import Decimal

from pydantic import BaseModel
from pydantic import Field
from pydantic import JsonValue
from pydantic import TypeAdapter
from pydantic import model_validator

from modules.datagen.contracts.core import AgentCallRecord
from modules.datagen.contracts.core import AgentError
from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import AttemptRecord
from modules.datagen.contracts.core import AuditRecord
from modules.datagen.contracts.core import CaseRecord
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import Digest
from modules.datagen.contracts.core import DispatchReceipt
from modules.datagen.contracts.core import DispositionRecord
from modules.datagen.contracts.core import Nonempty
from modules.datagen.contracts.core import ReleaseManifest
from modules.datagen.contracts.core import RunPlan
from modules.datagen.contracts.core import Usage
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.runtime.profiles import DigestContract
from modules.datagen.runtime.profiles import CapabilityVerifierID
from modules.datagen.runtime.profiles import RawVerifierID
from modules.datagen.runtime.profiles import Role
from modules.datagen.runtime.profiles import RoleModelProfile
from modules.datagen.runtime.profiles import STUDENT_ROLES


class RegistryRecipeIdentity(DigestContract):
    schema_version: Literal["2"]
    registry_hash: Digest
    source_hash: Digest
    catalog_hash: Digest
    runtime_hash: Digest
    schema_hash: Digest
    prompt_hash: Digest
    examples_hash: Digest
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


class RegistryRunPlan(RunPlan):
    schema_version: Literal["2"]
    recipe: RegistryRecipeIdentity


class RequestProvenance(Contract):
    schema_version: Literal["2"]
    role: Role
    profile_id: Nonempty
    profile_hash: Digest
    registry_hash: Digest
    request_hash: Digest
    output_schema_hash: Digest
    recipe_hash: Digest
    wire_body_hash: Digest
    endpoint_url: Nonempty
    parameter_policy_hash: Digest
    capability_hash: Digest
    tariff_hash: Digest


class PreparedRequest(RequestProvenance, DigestContract):
    wire_body: ArtifactRef
    method: Literal["POST"]


    def validate_for(
        self,
        profile: RoleModelProfile,
        body: bytes,
        *,
        registry_hash: str,
        recipe_hash: str,
    ) -> None:

        request = type(self).model_validate(self.model_dump(mode="python"))
        profile = RoleModelProfile.model_validate(profile.model_dump(mode="python"))
        if (
            request.profile_id != profile.profile_id
            or request.profile_hash != profile.digest()
            or request.role not in profile.permitted_roles
            or request.registry_hash != registry_hash
            or request.recipe_hash != recipe_hash
            or request.endpoint_url != profile.endpoint_url
            or request.parameter_policy_hash != profile.parameters.digest()
            or request.capability_hash != profile.capability.digest()
            or request.tariff_hash != profile.tariff.digest()
            or canonical_hash(body) != request.wire_body_hash
            or len(body) != request.wire_body.size_bytes
        ):
            raise ValueError(
                "prepared request differs from frozen profile, recipe or wire body"
            )
        body.decode("utf-8")


class RegistryInputTokenBound(RequestProvenance):
    method: Literal["pinned_tokenizer", "certified_model_input_cap"]
    input_tokens: Annotated[int, Field(gt=0, strict=True)]
    output_tokens: Annotated[int, Field(gt=0, strict=True)]
    prepared_request_hash: Digest
    model_hash: Digest
    tokenizer_hash: Digest
    evidence_refs: Annotated[tuple[ArtifactRef, ...], Field(min_length=1)]

    def validate_for(
        self, prepared: PreparedRequest, profile: RoleModelProfile
    ) -> None:
        bound = type(self).model_validate(self.model_dump(mode="python"))
        prepared = PreparedRequest.model_validate(prepared.model_dump(mode="python"))
        profile = RoleModelProfile.model_validate(profile.model_dump(mode="python"))
        if (
            any(
                getattr(bound, name) != getattr(prepared, name)
                for name in RequestProvenance.model_fields
            )
            or bound.prepared_request_hash != prepared.digest()
            or bound.profile_hash != profile.digest()
            or bound.model_hash != profile.model_hash
            or bound.tokenizer_hash != profile.tokenizer_hash
            or bound.input_tokens > profile.input_capacity
        ):
            raise ValueError("bound differs from prepared request or profile")
        independent = (
            profile.capability.output_cap_semantics == "independent_server_max"
        )
        expected_output = (
            profile.max_output_tokens
            if independent
            else profile.parameters.max_output_tokens
        )
        if bound.output_tokens != expected_output or (
            (independent or bound.method == "certified_model_input_cap")
            and bound.input_tokens != profile.input_capacity
        ):
            raise ValueError("bound cannot lower uncertified independent model maxima")
        if (
            profile.capability.verifier_id
            == CapabilityVerifierID.DEEPSEEK_FLASH_REQUESTED_CAP
            and (
                bound.method != "pinned_tokenizer"
                or bound.input_tokens + bound.output_tokens > profile.input_capacity
            )
        ):
            raise ValueError(
                "reviewed Flash requires complete tokenizer input plus requested output to fit context"
            )


class RegistryDispatchReceipt(DispatchReceipt, RequestProvenance):
    prepared_request_hash: Digest

    def validate_for(
        self,
        prepared: PreparedRequest,
        profile: RoleModelProfile,
        bound: RegistryInputTokenBound,
    ) -> None:
        receipt = type(self).model_validate(self.model_dump(mode="python"))
        bound.validate_for(prepared, profile)
        if (
            any(
                getattr(receipt, name) != getattr(prepared, name)
                for name in RequestProvenance.model_fields
            )
            or receipt.prepared_request_hash != prepared.digest()
            or receipt.model != profile.requested_model
            or receipt.reserved_input_tokens != bound.input_tokens
            or receipt.reserved_output_tokens != bound.output_tokens
            or receipt.reserved_cost_usd
            != receipt.reserved_tokens
            * max(profile.tariff.input_per_token, profile.tariff.output_per_token)
        ):
            raise ValueError(
                "receipt differs from authoritative prepared request, bound or tariff"
            )


class ProfiledAgentCallRecord(AgentCallRecord):
    schema_version: Literal["2"]
    dispatch: RegistryDispatchReceipt
    prepared_request: ArtifactRef
    profile_hash: Digest
    observed_model: Nonempty | None
    native_reasoning: ArtifactRef | None

    @model_validator(mode="after")
    def captured_identity(self):
        if (
            self.call_id != self.dispatch.dispatch_id
            or self.profile_hash != self.dispatch.profile_hash
            or self.output_schema_hash != self.dispatch.output_schema_hash
            or self.prepared_request.sha256 != self.dispatch.prepared_request_hash
        ):
            raise ValueError("profiled call differs from its dispatch identity")
        if self.dispatch.role in STUDENT_ROLES:
            raise ValueError("student completions require distinct capture records")
        return self


class StudentCompletionBinding(DigestContract):
    schema_version: Literal["2"]
    run_id: Nonempty
    binding_hash: Digest
    episode_hash: Digest
    mode: Literal["student_reasoning", "base_reasoning", "student_no_prefix"]
    row_hash: Digest
    target_hash: Digest
    model_hash: Digest
    renderer_hash: Digest
    tokenizer_hash: Digest
    supplied_prefix_hash: Digest
    profile_id: Nonempty
    profile_hash: Digest
    registry_hash: Digest
    prompt: ArtifactRef
    diagnostic_forced_close: Literal[False] = False

    def expected_run(self) -> dict:
        return {
            key: getattr(self, key)
            for key in (
                "run_id",
                "mode",
                "row_hash",
                "target_hash",
                "model_hash",
                "renderer_hash",
                "supplied_prefix_hash",
            )
        }


RegistryPersistenceRecord = Annotated[
    ProfiledAgentCallRecord | StudentCaptureRecord, Field(discriminator="record_type")
]
_registry_record_adapter = TypeAdapter(RegistryPersistenceRecord)


def parse_registry_record(payload: bytes) -> RegistryPersistenceRecord:
    from modules.datagen.checks.engine import strict_json

    return _registry_record_adapter.validate_python(strict_json(payload))


class _VersionHeader(BaseModel):
    schema_version: Literal["2"]


def parse_run_plan(payload: bytes) -> RunPlan | RegistryRunPlan:

    from modules.datagen.checks.engine import strict_json

    data = strict_json(payload)
    if isinstance(data, dict) and "schema_version" not in data:
        return RunPlan.model_validate(data)
    if isinstance(data, dict) and data.get("schema_version") == "3":
        from modules.datagen.contracts.jobs import JobRunPlan

        return JobRunPlan.model_validate(data)
    if isinstance(data, dict) and data.get("schema_version") == "4":
        from modules.datagen.contracts.native_episode import NativeEpisodeRunPlan

        return NativeEpisodeRunPlan.model_validate(data)
    _VersionHeader.model_validate(data)
    return RegistryRunPlan.model_validate(data)


def parse_dispatch_receipt(payload: bytes) -> DispatchReceipt | RegistryDispatchReceipt:
    from modules.datagen.checks.engine import strict_json

    data = strict_json(payload)
    if isinstance(data, dict) and "schema_version" not in data:
        return DispatchReceipt.model_validate(data)
    _VersionHeader.model_validate(data)
    return RegistryDispatchReceipt.model_validate(data)


def record_identity(record) -> str:
    from modules.datagen.contracts.native_episode import NativeCompletionCaptureRecord
    from modules.datagen.contracts.jobs import JobCandidateRecord
    from modules.datagen.contracts.job_runtime import CandidateDispositionRecord

    if isinstance(record, CandidateDispositionRecord):
        return "candidate_disposition:" + canonical_hash(record)
    if isinstance(record, JobCandidateRecord):
        return record.identity()
    if isinstance(record, StudentCaptureRecord):
        return "student_capture:" + record.capture_id
    if isinstance(record, NativeCompletionCaptureRecord):
        return "native_completion_capture:" + record.capture_id
    if isinstance(record, AgentCallRecord):
        return "call:" + record.call_id
    if isinstance(record, CaseRecord):
        return f"case:{record.case.slot_id}:{record.case.case_version}"
    if isinstance(record, AttemptRecord):
        return "attempt:" + record.attempt.attempt_id
    if isinstance(record, AuditRecord):
        return "audit:" + record.audit_run_id
    if isinstance(record, DispositionRecord):
        return "disposition:" + canonical_hash(record)
    if isinstance(record, ReleaseManifest):
        return "release:" + record.release_id
    raise ValueError("unsupported persistence identity")


class VerifiedProviderCapture(Contract):


    verifier_id: RawVerifierID
    dispatch_id: Nonempty
    profile_hash: Digest
    prepared_request_hash: Digest
    observed_model: Nonempty
    generation: dict[str, JsonValue] | None
    continuation: bytes | None
    native_reasoning: bytes | None
    termination: Literal["stop", "tool_calls", "length", "error", "empty"]
    usage: Usage | None


class CaptureVerificationError(ValueError):
    def __init__(self, reason_code: str):
        self.reason_code = reason_code
        super().__init__(reason_code)


class ProviderCaptureVerifier(Protocol):
    def __call__(
        self,
        record: ProfiledAgentCallRecord | StudentCaptureRecord,
        profile: RoleModelProfile,
        prepared_request: PreparedRequest,
        ledger,
        *,
        output_type: type[BaseModel] | None = None,
    ) -> VerifiedProviderCapture: ...
