from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal
from pydantic import Field
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import Digest
from modules.datagen.contracts.core import Nonempty
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.checks.engine import strict_json
from modules.datagen.runtime.rendering.jobs import NativeNameProjection
from modules.datagen.runtime.rendering.jobs import PROJECTION_HASH
from modules.datagen.contracts.job_runtime import CandidateCheck
from modules.datagen.graphs.jobs import JobChecker
from modules.datagen.graphs.jobs import checker_input


class ExpectedFunction(Contract):
    name: Nonempty
    arguments: str


class TeacherReference(Contract):
    schema_version: Literal["3"] = "3"
    reference_id: Nonempty
    actions: tuple[ExpectedFunction, ...]
    relaxed_alternatives: tuple[tuple[ExpectedFunction, ...], ...] = ()
    allow_fuzzy_json: bool = False
    allow_relaxed: bool = False
    require_reasoning: bool = True
    max_reasoning_characters: int = Field(default=16384, gt=0)

    def model_post_init(self, context):
        for actions in (self.actions, *self.relaxed_alternatives):
            for action in actions:
                if not isinstance(strict_json(action.arguments), dict):
                    raise ValueError(
                        "reference action arguments must be strict JSON objects"
                    )
        if self.relaxed_alternatives and not self.allow_relaxed:
            raise ValueError("relaxed references require explicit reviewed policy")


class ComparisonReceipt(Contract):
    schema_version: Literal["3"] = "3"
    comparison_id: Literal[
        "teacher_reference.v1", "writer_contract.v1", "diagnostic_observation.v1"
    ]
    checker_hash: Digest
    input_hash: Digest
    reference_hash: Digest
    projection_hash: Digest
    classification: Literal[
        "exact",
        "fuzzy_ok",
        "relaxed",
        "unmatched",
        "unknown",
        "writer_contract",
        "diagnostic_observed",
    ]
    full_action_match: bool
    reason_codes: tuple[Nonempty, ...]


def _semantics(actions):
    return tuple((a.name, canonical_bytes(strict_json(a.arguments))) for a in actions)


@dataclass(frozen=True)
class TeacherReferenceChecker:
    ledger: object
    references: dict[str, TeacherReference]
    identity: str = "teacher_reference.v1"

    def __post_init__(self):
        object.__setattr__(self, "references", MappingProxyType(dict(self.references)))

    @property
    def checker_hash(self):
        return canonical_hash(
            {
                "identity": self.identity,
                "projection": PROJECTION_HASH,
                "references": {
                    key: value.model_dump(mode="json")
                    for key, value in sorted(self.references.items())
                },
            }
        )

    def port(self):
        return JobChecker(self.checker_hash, self.check)

    def check(self, packet, result):
        digest = canonical_hash(checker_input(packet, result))
        reference = self.references.get(packet.job_id)
        if reference is None:
            return CandidateCheck(
                status="unknown",
                input_hash=digest,
                evidence_refs=(),
                reason_codes=("teacher_reference_missing",),
            )
        classification = "unmatched"
        full = False
        reasons = []
        parsed = result.parsed_output or {}
        reasoning = parsed.get("reasoning_content")
        try:
            projection = NativeNameProjection.from_tools(packet.tools)
            actions = tuple(
                ExpectedFunction(
                    name=projection.source_name(call["function"]["name"]),
                    arguments=call["function"]["arguments"],
                )
                for call in parsed.get("tool_calls", ())
            )

            full = _semantics(actions) == _semantics(reference.actions)
            if actions == reference.actions:
                classification = "exact"
            elif full and reference.allow_fuzzy_json:
                classification = "fuzzy_ok"
            elif reference.allow_relaxed and any(
                _semantics(actions) == _semantics(alt)
                for alt in reference.relaxed_alternatives
            ):
                classification = "relaxed"
            if classification == "unmatched":
                reasons.append("action_unmatched")
            if reference.require_reasoning and (
                not isinstance(reasoning, str) or not reasoning.strip()
            ):
                reasons.append("reasoning_missing")
            if (
                isinstance(reasoning, str)
                and len(reasoning) > reference.max_reasoning_characters
            ):
                reasons.append("reasoning_budget_exceeded")
        except (ValueError, TypeError, KeyError):
            reasons.append("malformed_or_unknown_action")
        status = "fail" if reasons else "pass"
        reasons = tuple(reasons) or ("action_" + classification,)
        receipt = ComparisonReceipt(
            comparison_id=self.identity,
            checker_hash=self.checker_hash,
            input_hash=digest,
            reference_hash=canonical_hash(reference),
            projection_hash=PROJECTION_HASH,
            classification=classification,
            full_action_match=full,
            reason_codes=reasons,
        )
        return CandidateCheck(
            status=status,
            input_hash=digest,
            evidence_refs=(self.ledger.put_artifact(canonical_bytes(receipt)),),
            full_action_match=full and status == "pass",
            reason_codes=reasons,
        )


@dataclass(frozen=True)
class OutputContractChecker:


    ledger: object
    purpose: Literal["utterance_writer", "diagnostic"]
    max_content_characters: int = 16384


    def port(self):
        return JobChecker(self.checker_hash, self.check)

    def check(self, packet, result):
        digest = canonical_hash(checker_input(packet, result))
        parsed = result.parsed_output or {}
        classification = (
            "writer_contract"
            if self.purpose == "utterance_writer"
            else "diagnostic_observed"
        )
        strings = [value for value in parsed.values() if isinstance(value, str)]
        valid = bool(parsed) and packet.job_type == self.purpose
        if self.purpose == "utterance_writer":
            valid = (
                valid
                and bool(strings)
                and all(
                    value.strip() and len(value) <= self.max_content_characters
                    for value in strings
                )
            )
        reasons = (classification,) if valid else ("output_contract_failed",)
        receipt = ComparisonReceipt(
            comparison_id="writer_contract.v1"
            if self.purpose == "utterance_writer"
            else "diagnostic_observation.v1",
            checker_hash=self.checker_hash,
            input_hash=digest,
            reference_hash=packet.expected_contract_hash,
            projection_hash=PROJECTION_HASH,
            classification=classification,
            full_action_match=False,
            reason_codes=reasons,
        )
        return CandidateCheck(
            status="pass" if valid else "fail",
            input_hash=digest,
            reason_codes=reasons,
            evidence_refs=(self.ledger.put_artifact(canonical_bytes(receipt)),),
            full_action_match=False,
        )
