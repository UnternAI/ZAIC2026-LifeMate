from __future__ import annotations
from typing import Annotated
from typing import Literal
from pydantic import Field
from pydantic import JsonValue
from pydantic import model_validator
from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import Digest
from modules.datagen.contracts.core import Nonempty


class CandidateDispositionRecord(Contract):
    schema_version: Literal["3"] = "3"
    record_type: Literal["candidate_disposition"] = "candidate_disposition"
    run_id: Nonempty
    slot_id: Nonempty
    recipe_hash: Digest
    disposition: Literal["accepted", "rejected", "blocked_infra", "unsent"]
    attempt_id: Nonempty | None = None
    reason_codes: Annotated[tuple[Nonempty, ...], Field(min_length=1)]
    evidence_refs: tuple[ArtifactRef, ...]
    candidate_ids: tuple[Nonempty, ...] = ()
    selected_candidate_ids: tuple[Nonempty, ...] = ()
    supersedes: Digest | None = None

    @model_validator(mode="after")
    def accepted_has_candidate(self):
        if self.disposition == "accepted" and (
            not self.selected_candidate_ids
            or not self.candidate_ids
            or not self.evidence_refs
        ):
            raise ValueError(
                "candidate acceptance needs immutable candidate and policy evidence"
            )
        return self


class CandidateCheck(Contract):
    status: Literal["pass", "fail", "unknown"]
    reason_codes: Annotated[tuple[Nonempty, ...], Field(min_length=1)]
    input_hash: Digest
    evidence_refs: tuple[ArtifactRef, ...]
    full_action_match: bool = False

    @model_validator(mode="after")
    def pass_requires_evidence(self):
        if self.status == "pass" and not self.evidence_refs:
            raise ValueError("candidate pass requires evidence")
        return self


class JobDispatchResult(Contract):
    attempt_id: Nonempty
    dispatch_ids: tuple[Nonempty, ...]
    raw_response_refs: tuple[ArtifactRef, ...]
    parsed_output: dict[str, JsonValue] | None
    delivery: Literal[
        "response_captured", "delivery_unknown", "confirmed_not_sent", "unsent"
    ]
    reason_codes: tuple[Nonempty, ...] = ()
