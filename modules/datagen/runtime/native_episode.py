from __future__ import annotations

from dataclasses import dataclass, field
import asyncio
import math
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Mapping, Protocol


from modules.datagen.contracts.core import AgentResult, canonical_bytes, provider_schema
from modules.datagen.contracts.native_episode import (
    NATIVE_EPISODE_PROTOCOL_HASH,
    NativeCompletionPacket,
    NativeEpisodeGen,
    NativeEpisodePacket,
    NativeEpisodeRunPlan,
)
from modules.datagen.contracts.registry import PreparedRequest, RegistryInputTokenBound
from modules.datagen.runtime.profiles import (
    Adapter,
    CapabilityPolicy,
    CapabilityVerifierID,
    EpisodeParameterPolicy,
    FreshnessClock,
    JobParameterPolicy,
    Role,
    RoleModelProfile,
    RoleModelRegistry,
    TariffPolicy,
    TariffVerifierID,
    STUDENT_ROLES,
)

if TYPE_CHECKING:
    from modules.datagen.runtime.storage.ledger import Ledger


class NativeInputBoundFactory(Protocol):
    def __call__(
        self, profile: RoleModelProfile, prepared: PreparedRequest, ledger: Ledger
    ) -> RegistryInputTokenBound: ...


class NativeTokenBoundPolicy(Protocol):
    def __call__(self, bound: RegistryInputTokenBound, ledger: Ledger) -> bool: ...


def reserve_native_request(ledger, packet, input_bound_factory):

    from modules.datagen.runtime.transport import prepare_request

    profile = resolve_episode_profile(ledger, packet)
    prepared = prepare_request(
        ledger=ledger,
        role=packet.role,
        request_bytes=packet.request_bytes(),
        output_type=NativeEpisodeGen
        if isinstance(packet, NativeEpisodePacket)
        else None,
    )
    bound = RegistryInputTokenBound.model_validate_json(
        canonical_bytes(input_bound_factory(profile, prepared, ledger))
    )
    bound.validate_for(prepared, profile)
    total = bound.input_tokens + bound.output_tokens
    receipt = ledger.reserve_call(
        packet.logical_key,
        ledger.plan.recipe.digest(),
        total,
        total * max(profile.tariff.input_per_token, profile.tariff.output_per_token),
        slot_id=packet.slot_id,
        attempt_id=packet.attempt_id,
        request_hash=prepared.request_hash,
        output_schema_hash=prepared.output_schema_hash,
        reserved_input_tokens=bound.input_tokens,
        reserved_output_tokens=bound.output_tokens,
        input_bound=bound,
        role=packet.role,
        profile_id=profile.profile_id,
        prepared_request=prepared,
    )
    return profile, prepared, receipt


@dataclass(frozen=True)
class NativeProfileBinding:


    provider_name: str
    role: Role
    protocol: Literal["native_tool", "structured_json", "raw_text"]
    thinking: Literal["enabled", "disabled", "not_applicable"]
    effort: Literal["low", "high", "max"]
    profile_id: str

    def __post_init__(self):
        object.__setattr__(self, "role", Role(self.role))
        if (
            not self.provider_name
            or not self.profile_id
            or self.protocol not in {"native_tool", "structured_json", "raw_text"}
            or self.thinking not in {"enabled", "disabled", "not_applicable"}
            or self.effort not in {"low", "high", "max"}
        ):
            raise ValueError("native profile route requires explicit supported values")


@dataclass(frozen=True)
class NativeStudentProfileBinding:


    thinking_profile_id: str
    action_profile_id: str

    def __post_init__(self):
        if not self.thinking_profile_id or not self.action_profile_id:
            raise ValueError(
                "native student phases require explicit profile identities"
            )


def resolve_episode_profile(
    ledger, packet: NativeEpisodePacket | NativeCompletionPacket
) -> RoleModelProfile:
    if not isinstance(ledger.plan, NativeEpisodeRunPlan):
        raise ValueError("native episode request requires a full NativeEpisodeRunPlan")
    packet = type(packet).model_validate(packet.model_dump(mode="python"))
    if packet.slot_id not in ledger.plan.planned_slot_ids:
        raise ValueError("native episode request has an unplanned slot")
    if packet.source_manifest_hash != ledger.plan.recipe.source_hash:
        raise ValueError("native episode source differs from the frozen plan")
    if (
        ledger.plan.per_group_cost_usd
        and packet.budget_group not in ledger.plan.per_group_cost_usd
    ):
        raise ValueError("native episode budget group has no frozen ceiling")
    allowed = {
        (assignment.role, assignment.profile_id)
        for assignment in ledger.plan.profile_assignments
    }
    if (packet.role, packet.profile_id) not in allowed:
        raise ValueError(
            "native episode profile is not assigned to this role in the frozen plan"
        )
    profiles = [
        profile
        for profile in ledger.registry.profiles
        if profile.profile_id == packet.profile_id
    ]
    if len(profiles) != 1:
        raise ValueError("native episode profile is absent from the frozen registry")
    profile = profiles[0]
    if isinstance(packet, NativeCompletionPacket):
        if (
            profile.adapter != Adapter.QWEN_COMPLETION
            or packet.role not in profile.permitted_roles
            or isinstance(
                profile.parameters, (EpisodeParameterPolicy, JobParameterPolicy)
            )
            or packet.max_output_tokens != profile.parameters.max_output_tokens
            or packet.renderer_hash != ledger.plan.recipe.renderer_hash
            or packet.tokenizer_hash != profile.tokenizer_hash
            or packet.tokenizer_hash != ledger.plan.recipe.tokenizer_hash
        ):
            raise ValueError(
                "native student completion differs from its frozen greedy profile/renderer"
            )
    elif (
        packet.role not in profile.permitted_roles
        or not isinstance(profile.parameters, EpisodeParameterPolicy)
        or packet.protocol != profile.parameters.protocol
    ):
        raise ValueError("native episode role/protocol differs from reviewed profile")
    return profile
