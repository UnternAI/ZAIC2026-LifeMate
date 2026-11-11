from __future__ import annotations

from enum import StrEnum
from types import MappingProxyType
from typing import Literal

from pydantic import Field, model_validator

from modules.datagen.contracts.core import Contract, canonical_hash


class PromptRole(StrEnum):
    AUTHOR = "author"
    WRITER = "writer"
    SOLVER = "solver"
    VETTER = "vetter"
    COMPLETION = "completion"
    LOOKUP = "lookup"


class ProtocolProfileId(StrEnum):
    BLIND_EPISODE = "blind_episode_inline.vi.v2"
    STEP_ENRICHMENT = "step_enrichment.v8_4"
    STRUCTURED_REVIEW = "structured_review.v1"
    STRUCTURED_GENERATION = "structured_generation.v1"
    RAW_WRITER = "utterance_writer.v1"


class PromptExperiment(StrEnum):
    CONTROL = "control"
    PROTOCOL = "protocol"
    INDEPENDENT_WORK = "independent_work"
    COMPOSED = "composed"


class ProtocolProfile(Contract):
    profile_id: ProtocolProfileId
    wire: Literal["native_tools", "structured_json", "raw_text"]
    roles: tuple[PromptRole, ...] = Field(min_length=1)
    reasoning_language: Literal["vietnamese", "role_schema", "source_request"]
    tool_call_policy: Literal["at_most_one", "ordered_native_calls", "none"]
    reasoning_location: Literal[
        "message_content", "captured_reasoning", "role_schema", "not_requested"
    ]
    reasoning_max_words: int | None = Field(default=None, gt=0)
    hint_version: str | None = None

    @property
    def identity(self) -> str:
        return canonical_hash(self)


_PROFILES = MappingProxyType(
    {
        ProtocolProfileId.BLIND_EPISODE: ProtocolProfile(
            profile_id=ProtocolProfileId.BLIND_EPISODE,
            wire="native_tools",
            roles=(PromptRole.SOLVER,),
            reasoning_language="vietnamese",
            tool_call_policy="at_most_one",
            reasoning_location="message_content",
            reasoning_max_words=90,
        ),
        ProtocolProfileId.STEP_ENRICHMENT: ProtocolProfile(
            profile_id=ProtocolProfileId.STEP_ENRICHMENT,
            wire="native_tools",
            roles=(PromptRole.SOLVER,),
            reasoning_language="vietnamese",
            tool_call_policy="at_most_one",
            reasoning_location="captured_reasoning",
            reasoning_max_words=200,
            hint_version="v8.4",
        ),
        ProtocolProfileId.STRUCTURED_REVIEW: ProtocolProfile(
            profile_id=ProtocolProfileId.STRUCTURED_REVIEW,
            wire="structured_json",
            roles=(PromptRole.VETTER, PromptRole.COMPLETION, PromptRole.LOOKUP),
            reasoning_language="role_schema",
            tool_call_policy="none",
            reasoning_location="role_schema",
        ),
        ProtocolProfileId.STRUCTURED_GENERATION: ProtocolProfile(
            profile_id=ProtocolProfileId.STRUCTURED_GENERATION,
            wire="structured_json",
            roles=(PromptRole.AUTHOR, PromptRole.WRITER),
            reasoning_language="source_request",
            tool_call_policy="none",
            reasoning_location="role_schema",
        ),
        ProtocolProfileId.RAW_WRITER: ProtocolProfile(
            profile_id=ProtocolProfileId.RAW_WRITER,
            wire="raw_text",
            roles=(PromptRole.WRITER,),
            reasoning_language="source_request",
            tool_call_policy="none",
            reasoning_location="not_requested",
        ),
    }
)


def protocol_profile(profile_id: ProtocolProfileId | str) -> ProtocolProfile:

    return _PROFILES[ProtocolProfileId(profile_id)]


def protocol_profiles() -> tuple[ProtocolProfile, ...]:
    return tuple(_PROFILES.values())


class PairedPromptResearch(Contract):


    schema_version: Literal["paired_prompt_research.v1"] = "paired_prompt_research.v1"
    evidence_id: str = Field(min_length=1)
    source_kind: Literal["user_supplied_aggregate"] = "user_supplied_aggregate"
    source_reference: str = Field(min_length=1)
    candidate: str = Field(min_length=1)
    baseline: str = Field(min_length=1)
    paired_steps: int = Field(gt=0)
    both_correct: int = Field(ge=0)
    both_incorrect: int = Field(ge=0)
    candidate_only_correct: int = Field(ge=0)
    baseline_only_correct: int = Field(ge=0)
    lora_seen_correct: tuple[int, int]
    call_stratum_counts: tuple[int, int]
    limitations: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def coherent(self):
        if (
            self.both_correct
            + self.both_incorrect
            + self.candidate_only_correct
            + self.baseline_only_correct
            != self.paired_steps
        ):
            raise ValueError("paired outcomes must cover the declared steps exactly")
        if any(
            type(value) is not int or not 0 <= value <= self.paired_steps
            for value in (*self.lora_seen_correct, *self.call_stratum_counts)
        ):
            raise ValueError(
                "aggregate counts must be integers inside the paired denominator"
            )
        return self

    @property
    def candidate_correct(self) -> int:
        return self.both_correct + self.candidate_only_correct

    @property
    def baseline_correct(self) -> int:
        return self.both_correct + self.baseline_only_correct

    @property
    def call_strata_require_audit(self) -> bool:
        return self.call_stratum_counts[0] != self.call_stratum_counts[1]
