from typing import Literal

from pydantic import Field, model_validator

from modules.datagen.contracts.core import (
    ArtifactRef,
    Contract,
    Digest,
    GateResult,
    Nonempty,
)
from modules.datagen.evaluation.post_blind_review import (
    ReviewReceipt,
    ReviewRequest,
    TurnReview,
)


class AdjudicationEvidence(Contract):
    candidate_hash: Digest
    source_class: Literal["c2", "enrichment", "c3"]
    source_receipts: tuple[ArtifactRef, ...] = Field(min_length=1)
    execution_receipts: tuple[ArtifactRef, ...] = Field(min_length=1)
    required_gates: tuple[Nonempty, ...] = Field(min_length=1)
    deterministic: tuple[GateResult, ...]
    oracle_consistency: Literal["pass", "fail", "unknown"]
    failure_owner: Literal["source", "oracle", "candidate"] = "candidate"


class AdjudicationInput(Contract):
    evidence: AdjudicationEvidence
    public_request: ReviewRequest
    original: TurnReview


class AdjudicationResult(Contract):
    candidate_hash: Digest
    input_hash: Digest
    context_hash: Digest
    status: Literal["pass", "fail", "unknown"]
    outcome: Literal[
        "keep_review",
        "rescue_candidate",
        "repair_sample",
        "repair_source",
        "repair_oracle",
        "quarantine",
    ]
    reason: Nonempty
    original: TurnReview
    independent_receipt: ReviewReceipt | None = None
    review_calls: int = Field(default=0, ge=0, le=1, strict=True)
    candidate_changed: Literal[False] = False
    full_gate_recheck_required: Literal[True] = True
    training_ready: Literal[False] = False
    release_eligible: Literal[False] = False
