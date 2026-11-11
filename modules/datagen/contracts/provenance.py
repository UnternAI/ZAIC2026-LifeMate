from typing import Literal
from pydantic import Field
from modules.datagen.contracts.core import Contract

Status = Literal["pass", "fail", "unknown"]


class ProvenanceCheck(Contract):
    path: str = Field(min_length=1, max_length=200)
    status: Status
    source_kind: str | None = Field(default=None, max_length=32)
    evidence_refs: tuple[str, ...] = Field(default=(), max_length=8)
    reason_code: Literal[
        "supported",
        "unsupported_literal",
        "uncited_source",
        "calculation_evidence_gap",
        "not_applicable",
    ]


class ProvenanceReview(Contract):
    status: Status
    checks: tuple[ProvenanceCheck, ...] = Field(max_length=128)


class ProvenanceTrace(Contract):
    outcome: Literal["passed", "abstained", "handback", "fallback", "exhausted"]
    original_request_sha256: str | None = None
    selected_request_sha256: str | None = None
    review: ProvenanceReview
