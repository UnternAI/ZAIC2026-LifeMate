from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from modules.datagen.contracts.core import Contract, Digest, Nonempty, canonical_hash
from modules.datagen.contracts.improvement import (
    CandidateProposal,
    RoundRecord,
    TuningContext,
)

PromptComponentName = Literal[
    "domain_guidance", "reasoning_guidance", "action_guidance", "self_check", "few_shot"
]


class FewShotProvenance(Contract):


    source_kind: Literal["invented"] = "invented"
    source_hash: Digest
    lineage_hash: Digest
    eligibility_receipt_hash: Digest
    split: Literal["training_eligible"] = "training_eligible"


class PromptComponent(Contract):
    name: PromptComponentName
    text: Nonempty
    few_shot_provenance: tuple[FewShotProvenance, ...] = ()


class PromptVersion(Contract):
    source_hash: Digest
    components: tuple[PromptComponent, ...] = Field(min_length=1)
    language_policy: Literal["vietnamese_with_technical_terms.v1"] = (
        "vietnamese_with_technical_terms.v1"
    )


    @property
    def identity(self) -> str:
        return canonical_hash(self)


class TextGradientFeedback(Contract):
    criterion_id: Nonempty
    root_cause: Nonempty
    observed: Nonempty
    expected: Nonempty
    evidence_hashes: tuple[Digest, ...] = Field(min_length=1)
    candidate_version: Digest
    tuning_cohort_hash: Digest
    stage: Literal["tuning"] = "tuning"
    status: Literal["pass", "fix"]
    prompt_component: PromptComponentName
    permitted_edit: Literal["preserve", "replace_shared_component"]
    required_retests: tuple[Nonempty, ...] = Field(min_length=1)


class GradientMemoryEntry(Contract):
    round_index: int = Field(ge=1, le=3)
    feedback: TextGradientFeedback


class PromptComponentPatch(Contract):
    component: PromptComponent
    previous_component_hash: Digest


class PromptPatchProposal(CandidateProposal):
    source_hash: Digest
    patches: tuple[PromptComponentPatch, ...] = Field(min_length=1)
    feedback_hashes: tuple[Digest, ...] = Field(min_length=1)


class TextGradientContext(TuningContext):
    prompt: PromptVersion
    memory: tuple[GradientMemoryEntry, ...] = ()


class TextGradientRoundRecord(RoundRecord):


    proposal: PromptPatchProposal
