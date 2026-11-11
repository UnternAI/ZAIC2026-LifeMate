from typing import Literal

from pydantic import Field, model_validator

from modules.datagen.contracts.core import ArtifactRef, Contract, Digest, Nonempty

SourceClass = Literal["c2", "enrichment", "c3"]
AuditDecision = Literal["accepted", "rejected", "unknown"]


class AuditCandidate(Contract):

    audit_id: Nonempty
    candidate_hash: Digest
    lineage_id: Nonempty
    source_class: SourceClass
    pool: AuditDecision
    criterion: Nonempty
    adapter: Nonempty
    capability: Nonempty


class AuditCohort(Contract):
    seed: int = Field(strict=True)
    per_stratum: int = Field(strict=True, gt=0)
    pool_hash: Digest
    tuning_hash: Digest
    selection_hash: Digest
    candidates: tuple[AuditCandidate, ...]
    population_counts: dict[str, int]
    excluded_tuning_count: int = Field(ge=0)
    frozen: Literal[True] = True
    training_ready: Literal[False] = False


class QualifiedAuditLabel(Contract):

    audit_id: Nonempty
    candidate_hash: Digest
    source_class: SourceClass
    criterion: Nonempty
    verdict: Literal["valid", "invalid", "unknown"]
    source_owner: Nonempty
    verifier_version: Nonempty
    receipts: tuple[ArtifactRef, ...] = Field(min_length=1)


class AuditObservation(Contract):
    audit_id: Nonempty
    before: AuditDecision
    after: AuditDecision

    reviewers: dict[str, AuditDecision] = Field(default_factory=dict)
    cost_usd: float | None = Field(default=None, ge=0)
    tokens: int | None = Field(default=None, strict=True, ge=0)
    latency_seconds: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def named_reviewers(self):
        if any(not name.strip() for name in self.reviewers):
            raise ValueError("reviewer identity must be nonempty")
        return self
