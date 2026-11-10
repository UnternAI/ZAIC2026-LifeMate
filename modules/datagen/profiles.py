from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Annotated, Literal, Protocol
from urllib.parse import urlsplit

from pydantic import AwareDatetime, ConfigDict, Field, model_validator

from .models import ArtifactRef, Contract, Digest, Nonempty, canonical_hash


class Role(str, Enum):
    AUTHOR = 'author'
    SOLVER = 'solver'
    SEMANTIC_REVIEWER = 'semantic_reviewer'
    CAUSAL_REVIEWER = 'causal_reviewer'
    FEEDBACK = 'feedback'
    STUDENT_REASONING = 'student_reasoning'
    BASE_REASONING = 'base_reasoning'
    STUDENT_NO_PREFIX = 'student_no_prefix'


STUDENT_ROLES = frozenset({Role.STUDENT_REASONING, Role.BASE_REASONING, Role.STUDENT_NO_PREFIX})


class RawVerifierID(str, Enum):
    PROVIDER_CAPTURE = 'provider_capture.v2'


class RuntimeFactoryID(str, Enum):
    PROFILED = 'profiled_sdk.v2'


class DigestContract(Contract):
    model_config = ConfigDict(revalidate_instances='always')

    def digest(self) -> str:
        return canonical_hash(self)


class ParameterPolicy(DigestContract):
    schema_mode: Literal['json_schema', 'json_object', 'completion']
    temperature: Annotated[Decimal, Field(ge=0, le=2)] | None
    seed: Annotated[int, Field(strict=True)] | None
    thinking: Literal['enabled', 'disabled', 'not_applicable']
    reasoning_effort: Literal['low', 'high', 'max'] | None
    max_output_tokens: Annotated[int, Field(gt=0, strict=True)]
    stop: tuple[Nonempty, ...]
    n: Literal[1]
    echo: Literal[False]
    stream: Literal[False]

    @model_validator(mode='before')
    @classmethod
    def exact_json_flags(cls, data):
        if isinstance(data, dict):
            for field, expected_type in (('n', int), ('echo', bool), ('stream', bool)):
                if field in data and type(data[field]) is not expected_type:
                    raise ValueError('completion flags require exact JSON scalar types')
        return data


class DatedEvidence(ProfileIdentity):
    evidence_id: Nonempty
    source_ids: Annotated[tuple[Nonempty, ...], Field(min_length=1)]
    source_refs: Annotated[tuple[ArtifactRef, ...], Field(min_length=1)]
    observed_at: AwareDatetime
    effective_from: AwareDatetime
    expires_at: AwareDatetime

    @model_validator(mode='after')
    def ordered_dates(self):
        if not self.observed_at <= self.effective_from < self.expires_at:
            raise ValueError('evidence interval must be ordered and nonempty')
        if any(d.utcoffset() != timezone.utc.utcoffset(d)
               for d in (self.observed_at, self.effective_from, self.expires_at)):
            raise ValueError('evidence dates must use UTC')
        return self


class CapabilityEvidence(DatedEvidence):
    verifier_id: CapabilityVerifierID
    parameter_policy_hash: Digest
    input_capacity: Annotated[int, Field(gt=0, strict=True)]
    max_output_tokens: Annotated[int, Field(gt=0, strict=True)]
    output_cap_semantics: Literal['independent_server_max', 'requested_cap']


class TariffEvidence(DatedEvidence):
    verifier_id: TariffVerifierID
    accounting_kind: Literal['provider_invoice', 'operator_accounting']
    input_per_token: Annotated[Decimal, Field(gt=0)]
    output_per_token: Annotated[Decimal, Field(gt=0)]


class RoleModelProfile(ProfileIdentity):
    permitted_roles: Annotated[tuple[Role, ...], Field(min_length=1)]
    parameters: ParameterPolicy
    input_capacity: Annotated[int, Field(gt=0, strict=True)]
    max_output_tokens: Annotated[int, Field(gt=0, strict=True)]
    capability: CapabilityEvidence
    tariff: TariffEvidence


class RoleAssignment(Contract):
    role: Role
    profile_id: Nonempty


class RoleModelRegistry(DigestContract):
    schema_version: Literal['2']
    profiles: Annotated[tuple[RoleModelProfile, ...], Field(min_length=1)]
    assignments: Annotated[tuple[RoleAssignment, ...], Field(min_length=1)]

    @model_validator(mode='after')
    def complete_unique_roles(self):
        profiles = {p.profile_id: p for p in self.profiles}
        roles = [a.role for a in self.assignments]
        if len(profiles) != len(self.profiles) or len(set(roles)) != len(roles) or set(roles) != set(Role):
            raise ValueError('registry requires unique profiles and exactly one assignment for every role')
        for assignment in self.assignments:
            profile = profiles.get(assignment.profile_id)
            if profile is None or assignment.role not in profile.permitted_roles:
                raise ValueError('assignment requires an existing role-permitted profile')
        return self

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

    def verify(self, profile: RoleModelProfile, evidence: CapabilityEvidence, ledger,
               *, now: datetime) -> None: ...


class TariffPolicy(Protocol):
    verifier_id: TariffVerifierID

    def verify(self, profile: RoleModelProfile, evidence: TariffEvidence, ledger,
               *, now: datetime) -> None: ...


class FreshnessClock(Protocol):
    def now(self) -> datetime: ...
