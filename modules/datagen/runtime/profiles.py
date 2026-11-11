from __future__ import annotations

from datetime import datetime
from datetime import timezone
from decimal import Decimal
from enum import Enum
from typing import Annotated
from typing import Literal
from typing import Protocol
from urllib.parse import urlsplit

from pydantic import AwareDatetime
from pydantic import ConfigDict
from pydantic import Field
from pydantic import model_validator

from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import Digest
from modules.datagen.contracts.core import Nonempty
from modules.datagen.contracts.core import canonical_hash


class Role(str, Enum):
    AUTHOR = "author"
    SOLVER = "solver"
    SEMANTIC_REVIEWER = "semantic_reviewer"
    CAUSAL_REVIEWER = "causal_reviewer"
    FEEDBACK = "feedback"
    STUDENT_REASONING = "student_reasoning"
    BASE_REASONING = "base_reasoning"
    STUDENT_NO_PREFIX = "student_no_prefix"


STUDENT_ROLES = frozenset(
    {Role.STUDENT_REASONING, Role.BASE_REASONING, Role.STUDENT_NO_PREFIX}
)


class RawVerifierID(str, Enum):
    PROVIDER_CAPTURE = "provider_capture.v2"


class RuntimeFactoryID(str, Enum):
    PROFILED = "profiled_sdk.v2"


class DigestContract(Contract):
    model_config = ConfigDict(revalidate_instances="always")

    def digest(self) -> str:
        return canonical_hash(self)


class ParameterPolicy(DigestContract):
    schema_mode: Literal["json_schema", "json_object", "completion"]
    temperature: Annotated[Decimal, Field(ge=0, le=2)] | None
    seed: Annotated[int, Field(strict=True)] | None
    thinking: Literal["enabled", "disabled", "not_applicable"]
    reasoning_effort: Literal["low", "high", "max"] | None
    max_output_tokens: Annotated[int, Field(gt=0, strict=True)]
    stop: tuple[Nonempty, ...]
    n: Literal[1]
    echo: Literal[False]
    stream: Literal[False]

    @model_validator(mode="before")
    @classmethod
    def exact_json_flags(cls, data):
        if isinstance(data, dict):
            for field, expected_type in (("n", int), ("echo", bool), ("stream", bool)):
                if field in data and type(data[field]) is not expected_type:
                    raise ValueError("completion flags require exact JSON scalar types")
        return data


class JobParameterPolicy(ParameterPolicy):


    schema_version: Literal["3"]
    protocol: Literal["native_tool", "structured_json", "raw_text"]
    purpose: Literal["teacher_step", "utterance_writer", "diagnostic"]
    omitted_parameters: tuple[
        Literal["thinking", "temperature", "reasoning_effort"], ...
    ]
    protocol_evidence_hash: Digest
    writer_variant: Literal["explicit_sampling", "provider_defaults"] | None = None

    @model_validator(mode="after")
    def exact_variant(self):
        if len(set(self.omitted_parameters)) != len(self.omitted_parameters):
            raise ValueError("omitted parameter names must be unique")
        if (
            self.purpose not in {"diagnostic", "utterance_writer"}
            and self.omitted_parameters
        ):
            raise ValueError("teacher variants require explicit parameters")
        if self.purpose == "utterance_writer":
            if self.protocol not in {"structured_json", "raw_text"}:
                raise ValueError("writer requires structured JSON")
            if self.writer_variant == "explicit_sampling":
                if (
                    self.protocol != "structured_json"
                    or self.temperature != 1
                    or self.thinking != "disabled"
                    or self.omitted_parameters
                ):
                    raise ValueError(
                        "sampled writer requires temperature one and disabled thinking"
                    )
            elif self.writer_variant == "provider_defaults":
                if set(self.omitted_parameters) != {
                    "thinking",
                    "temperature",
                    "reasoning_effort",
                }:
                    raise ValueError(
                        "default writer must omit all sampling/thinking controls"
                    )
            else:
                raise ValueError("writer requires an explicit reviewed variant")
        elif self.writer_variant is not None:
            raise ValueError("writer variant cannot select another job purpose")
        return self


class EpisodeParameterPolicy(ParameterPolicy):


    schema_version: Literal["4"] = "4"
    protocol: Literal["native_tool", "structured_json", "raw_text"]
    omitted_parameters: tuple[
        Literal["thinking", "temperature", "reasoning_effort", "stream", "n"], ...
    ] = ("stream", "n")
    protocol_evidence_hash: Digest
    max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    top_p: Annotated[Decimal, Field(gt=0, le=1)] | None = None
    user_id: Nonempty | None = None

    @model_validator(mode="after")
    def exact_episode_variant(self):
        if len(set(self.omitted_parameters)) != len(self.omitted_parameters):
            raise ValueError("episode omitted parameters must be unique")
        return self


class DatedEvidence(ProfileIdentity):
    evidence_id: Nonempty
    source_ids: Annotated[tuple[Nonempty, ...], Field(min_length=1)]
    source_refs: Annotated[tuple[ArtifactRef, ...], Field(min_length=1)]
    observed_at: AwareDatetime
    effective_from: AwareDatetime
    expires_at: AwareDatetime

    @model_validator(mode="after")
    def ordered_dates(self):
        if not self.observed_at <= self.effective_from < self.expires_at:
            raise ValueError("evidence interval must be ordered and nonempty")
        if any(
            d.utcoffset() != timezone.utc.utcoffset(d)
            for d in (self.observed_at, self.effective_from, self.expires_at)
        ):
            raise ValueError("evidence dates must use UTC")
        return self


class CapabilityEvidence(DatedEvidence):
    verifier_id: CapabilityVerifierID
    parameter_policy_hash: Digest
    input_capacity: Annotated[int, Field(gt=0, strict=True)]
    max_output_tokens: Annotated[int, Field(gt=0, strict=True)]
    output_cap_semantics: Literal["independent_server_max", "requested_cap"]


class TariffEvidence(DatedEvidence):
    verifier_id: TariffVerifierID
    accounting_kind: Literal["provider_invoice", "operator_accounting"]
    input_per_token: Annotated[Decimal, Field(gt=0)]
    output_per_token: Annotated[Decimal, Field(gt=0)]


class RoleModelProfile(ProfileIdentity):
    permitted_roles: Annotated[tuple[Role, ...], Field(min_length=1)]
    parameters: (
        GatewayJobParameterPolicy
        | GatewayEpisodeParameterPolicy
        | EpisodeParameterPolicy
        | JobParameterPolicy
        | ParameterPolicy
    )
    input_capacity: Annotated[int, Field(gt=0, strict=True)]
    max_output_tokens: Annotated[int, Field(gt=0, strict=True)]
    capability: CapabilityEvidence
    tariff: TariffEvidence


class RoleAssignment(Contract):
    role: Role
    profile_id: Nonempty


class RoleModelRegistry(DigestContract):
    schema_version: Literal["2", "native_teacher.v1", "native_student.v1"]
    profiles: Annotated[tuple[RoleModelProfile, ...], Field(min_length=1)]
    assignments: Annotated[tuple[RoleAssignment, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def complete_unique_roles(self):
        profiles = {p.profile_id: p for p in self.profiles}
        roles = [a.role for a in self.assignments]
        if (
            len(profiles) != len(self.profiles)
            or len(set(roles)) != len(roles)
            or (self.schema_version == "2" and set(roles) != set(Role))
        ):
            raise ValueError(
                "registry requires unique profiles and exactly one assignment for every role"
            )
        if self.schema_version == "native_teacher.v1" and (
            set(roles) & STUDENT_ROLES
            or any(
                set(profile.permitted_roles) & STUDENT_ROLES
                for profile in self.profiles
            )
        ):
            raise ValueError(
                "native teacher registry cannot include student roles or profiles"
            )
        if self.schema_version == "native_student.v1" and (
            not set(roles) <= STUDENT_ROLES
            or any(
                not set(profile.permitted_roles) <= STUDENT_ROLES
                or type(profile.parameters) is not ParameterPolicy
                or profile.adapter != Adapter.QWEN_COMPLETION
                for profile in self.profiles
            )
        ):
            raise ValueError(
                "native student registry requires only student roles and Qwen completion profiles"
            )
        for assignment in self.assignments:
            profile = profiles.get(assignment.profile_id)
            if profile is None or assignment.role not in profile.permitted_roles:
                raise ValueError(
                    "assignment requires an existing role-permitted profile"
                )
        return self

    def validate_native_teacher_plan(self, plan) -> None:

        if self.schema_version == "native_student.v1":
            return self._validate_native_student_plan(plan)
        if self.schema_version != "native_teacher.v1":
            return
        from modules.datagen.contracts.native_episode import NativeEpisodeRunPlan

        if not isinstance(plan, NativeEpisodeRunPlan):
            raise ValueError("native teacher registry requires a NativeEpisodeRunPlan")
        if plan.recipe.registry_hash != self.digest():
            raise ValueError("native teacher registry differs from its frozen plan")
        profiles = {profile.profile_id: profile for profile in self.profiles}
        used = {
            (assignment.role, assignment.profile_id)
            for assignment in plan.profile_assignments
        }
        defaults = {
            (assignment.role, assignment.profile_id) for assignment in self.assignments
        }
        if (
            {profile_id for _, profile_id in used} != set(profiles)
            or {role for role, _ in used} != {role for role, _ in defaults}
            or not defaults <= used
            or any(
                role in STUDENT_ROLES
                or profile_id not in profiles
                or role not in profiles[profile_id].permitted_roles
                or not isinstance(
                    profiles[profile_id].parameters, EpisodeParameterPolicy
                )
                for role, profile_id in used
            )
        ):
            raise ValueError(
                "native teacher plan must use exactly its declared profiles and default teacher roles"
            )

    def _validate_native_student_plan(self, plan) -> None:

        from modules.datagen.contracts.native_episode import NativeEpisodeRunPlan

        if not isinstance(plan, NativeEpisodeRunPlan):
            raise ValueError("native student registry requires a NativeEpisodeRunPlan")
        if plan.purpose != "diagnostic":
            raise ValueError("native student registry requires diagnostic purpose")
        if plan.recipe.registry_hash != self.digest():
            raise ValueError("native student registry differs from its frozen plan")
        profiles = {profile.profile_id: profile for profile in self.profiles}
        used = {
            (assignment.role, assignment.profile_id)
            for assignment in plan.profile_assignments
        }
        defaults = {
            (assignment.role, assignment.profile_id) for assignment in self.assignments
        }
        if (
            {profile_id for _, profile_id in used} != set(profiles)
            or {role for role, _ in used} != {role for role, _ in defaults}
            or not defaults <= used
            or any(
                role not in STUDENT_ROLES
                or profile_id not in profiles
                or role not in profiles[profile_id].permitted_roles
                or type(profiles[profile_id].parameters) is not ParameterPolicy
                or profiles[profile_id].adapter != Adapter.QWEN_COMPLETION
                for role, profile_id in used
            )
        ):
            raise ValueError(
                "native student plan must use exactly its declared profiles and default student roles"
            )

    def for_role(self, role: Role | str) -> RoleModelProfile:
        role = Role(role)
        assignment = next(a for a in self.assignments if a.role == role)
        return next(p for p in self.profiles if p.profile_id == assignment.profile_id)


class EvidenceVerificationError(ValueError):


    def __init__(self, reason_code: str):
        self.reason_code = reason_code
        super().__init__(reason_code)


class CapabilityPolicy(Protocol):
    verifier_id: CapabilityVerifierID

    def verify(
        self,
        profile: RoleModelProfile,
        evidence: CapabilityEvidence,
        ledger,
        *,
        now: datetime,
    ) -> None: ...


class TariffPolicy(Protocol):
    verifier_id: TariffVerifierID

    def verify(
        self,
        profile: RoleModelProfile,
        evidence: TariffEvidence,
        ledger,
        *,
        now: datetime,
    ) -> None: ...


class FreshnessClock(Protocol):
    def now(self) -> datetime: ...
