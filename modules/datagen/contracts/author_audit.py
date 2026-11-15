from typing import Literal

from pydantic import Field

from modules.datagen.contracts.native import ArtifactRef, Contract, Digest, Nonempty


class AuthorIssueEvidence(Contract):
    code: Nonempty
    message: str
    where: str | None = None


class AuthorAuditReceipt(Contract):
    schema_version: Literal["author_repair_round.v1"]
    scope: Nonempty
    case: Literal["c2", "c3"]
    round_index: int = Field(ge=1, le=3, strict=True)
    last_writer_logical_key: Nonempty | None
    candidate_sha256: Digest | None
    status: Literal["baseline", "accepted", "rejected"]
    reason: Nonempty
    issues: tuple[AuthorIssueEvidence, ...]
    fixed: tuple[AuthorIssueEvidence, ...]
    regressed: tuple[AuthorIssueEvidence, ...]
    criterion_evidence: Literal["observed_failure_resolution_only"]
    release_eligible: Literal[False]


class C3RestyleClaim(Contract):


    schema_version: Literal["c3_restyle_claim.v1"] = "c3_restyle_claim.v1"
    recipe_digest: Digest
    input_app_sha256: Digest
    owner_plan_id: Nonempty
    scope: Nonempty


class C3RestyleResult(Contract):


    schema_version: Literal["c3_restyle_result.v1"] = "c3_restyle_result.v1"
    claim_sha256: Digest
    generation: ArtifactRef
    author_round: int = Field(ge=1, le=3, strict=True)
    author_receipt_sha256: Digest
    output_app_sha256: Digest
