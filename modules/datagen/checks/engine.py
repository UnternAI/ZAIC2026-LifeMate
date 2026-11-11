from __future__ import annotations

from datetime import datetime
from datetime import timedelta
from decimal import Decimal
from decimal import InvalidOperation
from fractions import Fraction
import json
from pathlib import Path
from typing import Annotated
from typing import Awaitable
from typing import Callable
from typing import Literal
from typing import Mapping
from typing import Protocol
from zoneinfo import ZoneInfo

from pydantic import Field
from pydantic import JsonValue
from pydantic import model_validator

from modules.datagen.agents.base import AgentPort
from modules.datagen.contracts.core import AgentCallRecord
from modules.datagen.contracts.core import AgentResult
from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import CaseVersion
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import DecisionGen
from modules.datagen.contracts.core import Digest
from modules.datagen.contracts.core import GateResult
from modules.datagen.contracts.core import Nonempty
from modules.datagen.contracts.core import SemanticVerdictGen
from modules.datagen.contracts.core import SolverAttempt
from modules.datagen.contracts.core import ToolCall
from modules.datagen.contracts.core import VisiblePacket
from modules.datagen.contracts.core import canonical_bytes as _canonical_bytes
from modules.datagen.contracts.core import canonical_hash as _canonical_hash
from modules.datagen.contracts.core import provider_schema
from modules.datagen.contracts.core import render_field_spec
from modules.datagen.runtime.execution import Observation
from modules.datagen.runtime.execution import ReferenceReceipt
from modules.datagen.runtime.rendering.visibility import TurnPrefix
from modules.datagen.runtime.rendering.visibility import project_review
from modules.datagen.runtime.rendering.visibility import project_solver


def _json_value(value):
    if isinstance(value, Contract):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def canonical_bytes(value):
    return _canonical_bytes(_json_value(value))


def canonical_hash(value):
    return _canonical_hash(
        value if isinstance(value, bytes) else canonical_bytes(value)
    )


Status = Literal["pass", "fail", "unknown"]
REQUIRED_GATES = frozenset(
    {
        "SOURCE",
        "CASE_SEMANTICS",
        "ROLE_SPLIT",
        "SCHEMA",
        "EXECUTION",
        "GOAL_AND_TERMINAL",
        "VALUE_PROVENANCE",
        "REASONING_CAUSAL",
        "RENDER_AND_TOKENS",
        "ASR_RECOVERABILITY",
    }
)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def strict_json(payload: str | bytes):
    def nonfinite(value):
        raise ValueError("non-finite JSON number")

    return json.loads(payload, object_pairs_hook=_pairs, parse_constant=nonfinite)


def parse_tool_call(payload: str | bytes) -> ToolCall:

    return ToolCall.model_validate(strict_json(payload))


def _get(value, path: str):
    if not path.startswith("/"):
        raise ValueError("JSON pointer must start with /")
    for part in path[1:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        value = value[int(part)] if isinstance(value, (tuple, list)) else value[part]
    return value


def _argument_leaves(value, path=""):

    if isinstance(value, dict) and value:
        return {
            leaf
            for key, item in value.items()
            for leaf in _argument_leaves(
                item, path + "/" + key.replace("~", "~0").replace("/", "~1")
            )
        }
    if isinstance(value, list) and value:
        return {
            leaf
            for index, item in enumerate(value)
            for leaf in _argument_leaves(item, path + "/" + str(index))
        }
    return {path} if path else set()


def _equal(left, right):
    return canonical_bytes(left) == canonical_bytes(right)


class ResultCollection(Contract):
    path: Nonempty
    collection: Nonempty
    fields: Annotated[tuple[Nonempty, ...], Field(min_length=1)]


class VisibleCondition(Contract):
    path: Nonempty
    equals: JsonValue


class ArgumentBinding(Contract):
    path: Nonempty
    kind: Literal["entity", "literal", "number", "time", "request_text"]
    app: str | None = None
    collection: str | None = None
    field: str | None = None
    unit: str | None = None
    timezone: str | None = None
    allowed_values: tuple[JsonValue, ...] = ()
    text_source_paths: tuple[Nonempty, ...] = ()
    operation: (
        Literal["add", "subtract", "multiply", "divide", "add_duration"] | None
    ) = None
    operand_paths: tuple[Nonempty, ...] = ()
    condition: VisibleCondition | None = None


class ToolSemantics(Contract):
    name: Nonempty
    app: Nonempty
    effect: Literal["read", "write", "ask"]
    arguments: tuple[ArgumentBinding, ...] = ()
    collections: tuple[ResultCollection, ...] = ()


class OperandBinding(Contract):


    app: str | None = None
    collection: str | None = None
    field: str | None = None
    path: Nonempty
    unit_path: str | None = None
    timezone_path: str | None = None
    unit: Nonempty
    timezone: str | None = None


class CriteriaRegistry(Contract):


    version: Literal["1"] = "1"
    criteria: Annotated[tuple[GateCriteria, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def unique_members(self):
        if len({c.catalog_hash for c in self.criteria}) != len(self.criteria):
            raise ValueError("one exact criteria member per catalog is required")
        return self

    @property
    def catalog_hash(self):
        return canonical_hash(sorted(c.catalog_hash for c in self.criteria))

    def select(self, catalog, selected: GateCriteria) -> GateCriteria:
        checked = type(self).model_validate(self.model_dump(mode="python"))
        matches = [
            c for c in checked.criteria if c.catalog_hash == canonical_hash(catalog)
        ]
        if len(matches) != 1 or canonical_hash(matches[0]) != canonical_hash(selected):
            raise ValueError("unregistered catalog or changed frozen criteria")
        return matches[0]


class VisibleOperand(Contract):
    path: Nonempty
    unit: Nonempty
    timezone: str | None = None


class Derivation(Contract):
    argument_path: Nonempty
    operation: Literal["add", "subtract", "multiply", "divide", "add_duration"]
    operands: tuple[VisibleOperand, ...]
    unit: Nonempty
    timezone: str | None = None
    condition: VisibleCondition | None = None


class ValuePrefix(Contract):
    packet: VisiblePacket
    call: ToolCall
    derivations: tuple[Derivation, ...] = ()


class TextSpanReceipt(Contract):
    source_path: Nonempty
    start: Annotated[int, Field(ge=0)]
    end: Annotated[int, Field(gt=0)]
    source_hash: Digest
    value_hash: Digest
    transform: Literal["identity"] = "identity"


class ProvenanceReceipt(Contract):
    argument_path: Nonempty
    status: Status
    reason_codes: Annotated[tuple[Nonempty, ...], Field(min_length=1)]
    prefix_hash: Digest
    catalog_hash: Digest
    value_hash: Digest
    source_paths: tuple[Nonempty, ...] = ()
    text_spans: tuple[TextSpanReceipt, ...] = ()


def _tool(criteria, name):
    matches = [t for t in criteria.tools if t.name == name]
    return matches[0] if len(matches) == 1 else None


def _declared_tools(catalog):
    result = {}
    for entry in catalog:
        for tool in entry.get("tools", [entry]):
            if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
                raise ValueError("unsupported catalog tool shape")
            if tool["name"] in result:
                raise ValueError("duplicate catalog tool")
            result[tool["name"]] = tool
    return result


def _effect_matches(tool, declaration):
    return (
        tool is not None
        and declaration is not None
        and (
            declaration.get("kind") == tool.effect
            or tool.effect == "ask"
            and declaration.get("kind") == "meta"
        )
    )


def _literal_supported(value, rule, tool, declarations):


    if not any(_equal(value, v) for v in rule.allowed_values):
        return False
    if tool.effect == "ask":
        if isinstance(value, str):
            return value in declarations
        if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
            fields = {
                key
                for t in declarations.values()
                for key in t.get("parameters", {}).get("properties", {})
            }
            return all(v in fields for v in value)
        return False
    if not isinstance(value, str):
        return False
    node = declarations[tool.name].get("parameters", {})
    for key in rule.path.lstrip("/").split("/"):
        node = node.get("properties", {}).get(key, {})
    return any(_equal(value, v) for v in node.get("enum", ()))


def _visible_tree(packet):


    tree = packet.model_dump(
        mode="json", exclude={"packet_id", "catalog", "request", "history"}
    )
    for observation in tree["observations"]:
        result = observation.get("result")
        if isinstance(result, str):
            try:
                observation["result"] = strict_json(result)
            except (ValueError, TypeError):
                observation["result"] = None
    return tree


def _text_schema(declaration, argument_path):
    schema = declaration.get("parameters", {})
    for part in argument_path.lstrip("/").split("/"):
        if "x-ref" in schema:
            return None
        schema = schema.get("properties", {}).get(
            part.replace("~1", "/").replace("~0", "~"), {}
        )
    if schema.get("type") != "string" or "x-ref" in schema or "enum" in schema:
        return None
    return schema


def _trace_text(value, rule, prefix, declaration):
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or rule.app
        or rule.collection
        or rule.field
        or rule.allowed_values
        or _text_schema(declaration, rule.path) is None
        or not rule.text_source_paths
    ):
        return ()
    spans = []
    for path in rule.text_source_paths:
        source = _actual_user_text(prefix.packet, path)
        if source is None:
            continue
        start = 0
        while (index := source.find(value, start)) >= 0:
            end = index + len(value)
            start = index + 1
            connector = lambda c: c.isalnum() or c in "_-"
            if (index and connector(source[index - 1])) or (
                end < len(source) and connector(source[end])
            ):
                continue
            spans.append(
                TextSpanReceipt(
                    source_path=path,
                    start=index,
                    end=end,
                    source_hash=canonical_hash(source.encode("utf-8")),
                    value_hash=canonical_hash(value),
                    transform="identity",
                )
            )

    return tuple(spans) if len(spans) == 1 else ()


def trace_value(
    argument_path: str, prefix: ValuePrefix, catalog: GateCriteria
) -> ProvenanceReceipt:

    prefix = ValuePrefix.model_validate(prefix.model_dump(mode="python"))
    catalog = GateCriteria.model_validate(catalog.model_dump(mode="python"))
    value = None
    text_spans = ()
    status, reason, paths = "unknown", "missing_argument_binding", ()
    try:
        value = _get(prefix.call.arguments, argument_path)
        if (
            prefix.packet.role != "solver"
            or canonical_hash(prefix.packet.catalog) != catalog.catalog_hash
        ):
            raise ValueError("catalog mismatch")
        declarations = _declared_tools(prefix.packet.catalog)
        tool = _tool(catalog, prefix.call.name)
        if not _effect_matches(tool, declarations.get(prefix.call.name)):
            raise ValueError("unsupported tool effect semantics")
        rules = [r for r in tool.arguments if r.path == argument_path] if tool else []
        if len(rules) == 1:
            rule = rules[0]
            if rule.kind == "request_text":
                text_spans = _trace_text(
                    value, rule, prefix, declarations.get(prefix.call.name, {})
                )
                status, reason = (
                    ("pass", "actual_visible_user_text_span")
                    if text_spans
                    else ("unknown", "missing_or_ambiguous_user_text_span")
                )
                paths = tuple(span.source_path for span in text_spans)
            elif rule.kind == "literal":
                status = (
                    "pass"
                    if _literal_supported(value, rule, tool, declarations)
                    else "unknown"
                )
                reason = "pinned_literal" if status == "pass" else "unsupported_literal"
            elif rule.kind in {"number", "time"}:
                status, reason, paths = _derive(prefix, rule, catalog)
            elif rule.app and rule.collection and rule.field:
                for source_path, observation in _entity_observations(prefix.packet):
                    source = _tool(catalog, observation.get("name"))
                    if (
                        not source
                        or source.app != rule.app
                        or source.effect != "read"
                        or not _effect_matches(source, declarations.get(source.name))
                    ):
                        continue
                    for collection in source.collections:
                        if (
                            collection.collection != rule.collection
                            or rule.field not in collection.fields
                        ):
                            continue
                        try:
                            entities = _get(observation.get("result"), collection.path)
                            if not isinstance(entities, list):
                                continue
                            for j, entity in enumerate(entities):
                                if (
                                    isinstance(entity, dict)
                                    and rule.field in entity
                                    and _equal(entity[rule.field], value)
                                ):
                                    paths += (
                                        f"{source_path}{collection.path}/{j}/{rule.field}",
                                    )
                        except (KeyError, IndexError, TypeError, ValueError):
                            continue
                status, reason = (
                    ("pass", "visible_typed_entity")
                    if paths
                    else ("unknown", "entity_not_visible")
                )
    except (KeyError, IndexError, TypeError, ValueError):
        status, reason = "unknown", "invalid_or_missing_visible_binding"
    return ProvenanceReceipt(
        argument_path=argument_path,
        status=status,
        reason_codes=(reason,),
        prefix_hash=canonical_hash(prefix.packet.request_bytes()),
        catalog_hash=canonical_hash(catalog),
        value_hash=canonical_hash(value),
        source_paths=paths,
        text_spans=text_spans,
    )


class SemanticReviewReceipt(Contract):
    role: Literal["semantic_reviewer"] = "semantic_reviewer"
    scope: Literal["case", "terminal"]
    case_hash: Digest
    attempt_id: Nonempty
    turn_index: int | None
    criteria_hash: Digest
    projection_ref: ArtifactRef
    packet_ref: ArtifactRef
    call_id: Nonempty
    raw_ref: ArtifactRef
    verdict: SemanticVerdictGen
    receipt_ref: ArtifactRef


class CausalVerdictGen(SemanticVerdictGen):
    ...


class CausalReviewReceipt(Contract):
    role: Literal["causal_reviewer"] = "causal_reviewer"
    scope: Literal["decision"] = "decision"
    case_hash: Digest
    attempt_id: Nonempty
    turn_index: int
    criteria_hash: Digest
    projection_ref: ArtifactRef
    packet_ref: ArtifactRef
    call_id: Nonempty
    raw_ref: ArtifactRef
    verdict: CausalVerdictGen
    receipt_ref: ArtifactRef


class SolverSourceReceipt(Contract):
    turn_index: Annotated[int, Field(ge=0)]
    call_id: Nonempty


class AuditReceipts(Contract):
    solver_sources: tuple[SolverSourceReceipt, ...] = ()
    reference_ref: ArtifactRef | None = None
    semantic: tuple[SemanticReviewReceipt, ...] = ()
    causal: tuple[CausalReviewReceipt, ...] = ()
    derivations: dict[
        str, tuple[Derivation, ...]
    ] = {}


class EvidencePort(Protocol):
    def put_artifact(self, payload: bytes) -> ArtifactRef: ...
    def read_artifact(self, ref: ArtifactRef) -> bytes: ...
    def records(self, record_type: str | None = None) -> tuple: ...
    def attempt_checkpoints(self, attempt_id: str) -> tuple: ...


def _review_evidence_decisions(role, scope, attempt, turn):
    if role == "semantic_reviewer" and scope == "terminal":
        return attempt.decisions
    return attempt.decisions[:turn] if turn is not None else ()


async def dispatch_review(
    *,
    role: str,
    scope: str,
    case: CaseVersion,
    attempt: SolverAttempt,
    turn_index: int | None,
    criteria: GateCriteria,
    ledger: EvidencePort,
    run_agent: Callable[[VisiblePacket, type], Awaitable[AgentResult]],
):

    projection, packet = review_packets(
        role, scope, case, attempt, turn_index, criteria
    )
    projection_ref = ledger.put_artifact(projection.request_bytes())
    packet_ref = ledger.put_artifact(packet.request_bytes())
    for d in _review_evidence_decisions(role, scope, attempt, turn_index):
        if d.observation is not None:
            ledger.put_artifact(canonical_bytes(d.observation))
    output_type = (
        SemanticVerdictGen if role == "semantic_reviewer" else CausalVerdictGen
    )
    result = await run_agent(packet, output_type)
    if not result.ok or result.parsed_output is None or result.error is not None:
        raise ValueError(
            "review response unavailable; preserve L1 failure and block audit"
        )
    payload = dict(
        role=role,
        scope=scope,
        case_hash=case.case_hash,
        attempt_id=attempt.attempt_id,
        turn_index=turn_index,
        criteria_hash=canonical_hash(criteria),
        projection_ref=projection_ref,
        packet_ref=packet_ref,
        call_id=result.call_id,
        raw_ref=result.raw_ref,
        verdict=result.parsed_output,
    )
    cls = SemanticReviewReceipt if role == "semantic_reviewer" else CausalReviewReceipt
    ref = ledger.put_artifact(canonical_bytes(payload))
    return cls(**payload, receipt_ref=ref)


class ExternalProof(Contract):


    status: Status
    reason_codes: Annotated[tuple[Nonempty, ...], Field(min_length=1)]
    evidence_refs: Annotated[tuple[ArtifactRef, ...], Field(min_length=1)]
    applicability_ref: ArtifactRef | None = None


class ProofPort(Protocol):
    def verify(
        self,
        case: CaseVersion,
        attempt: SolverAttempt,
        criteria: GateCriteria,
        ledger: EvidencePort,
    ) -> ExternalProof: ...


class GateSuite:
    def __init__(
        self,
        ledger: EvidencePort,
        *,
        proof_ports: Mapping[str, ProofPort] | None = None,
        criteria_registry: CriteriaRegistry | None = None,
    ):
        self.ledger = ledger
        self.criteria_registry = criteria_registry
        if criteria_registry is not None:
            criteria_registry = CriteriaRegistry.model_validate(
                criteria_registry.model_dump(mode="python")
            )
            plan = getattr(ledger, "plan", None)
            if (
                plan is None
                or plan.recipe.criteria_hash != canonical_hash(criteria_registry)
                or plan.recipe.catalog_hash != criteria_registry.catalog_hash
            ):
                raise ValueError("registry differs from run criteria/catalog identity")

            self.criteria_registry = criteria_registry
        self.proof_ports = dict(proof_ports or {})
        if set(self.proof_ports) - {
            "SOURCE",
            "RENDER_AND_TOKENS",
            "ASR_RECOVERABILITY",
        }:
            raise ValueError("external ports cannot override core gates")


    def _agent_record(self, call_id):
        records = [r for r in self.ledger.records("agent_call") if r.call_id == call_id]
        if len(records) != 1:
            raise ValueError("missing independent captured SDK call")
        return records[0]

    def _review(self, receipt, case, attempt, criteria):
        cls = (
            SemanticReviewReceipt
            if isinstance(receipt, SemanticReviewReceipt)
            else CausalReviewReceipt
        )
        receipt = cls.model_validate(receipt.model_dump(mode="python"))
        if (
            receipt.case_hash != case.case_hash
            or receipt.attempt_id != attempt.attempt_id
            or receipt.criteria_hash != canonical_hash(criteria)
        ):
            raise ValueError("review identity mismatch")
        projection, packet = review_packets(
            receipt.role, receipt.scope, case, attempt, receipt.turn_index, criteria
        )
        if (
            self.ledger.read_artifact(receipt.projection_ref)
            != projection.request_bytes()
            or self.ledger.read_artifact(receipt.packet_ref) != packet.request_bytes()
            or self.ledger.read_artifact(receipt.receipt_ref)
            != canonical_bytes(receipt.model_dump(mode="json", exclude={"receipt_ref"}))
        ):
            raise ValueError("review projection/receipt mismatch")
        record = self._agent_record(receipt.call_id)
        output_type = (
            SemanticVerdictGen
            if receipt.role == "semantic_reviewer"
            else CausalVerdictGen
        )
        verdict = self._wire(record, output_type)
        if (
            record.dispatch.request_hash != canonical_hash(packet.request_bytes())
            or record.dispatch.attempt_id != attempt.attempt_id
            or record.dispatch.recipe_hash != case.recipe_hash
            or record.raw_response != receipt.raw_ref
            or not _equal(verdict, receipt.verdict)
        ):
            raise ValueError("review raw/request binding mismatch")
        return verdict


def episode_verified(results: list[GateResult], required_names) -> bool:

    required = tuple(required_names)
    if (
        not required
        or not REQUIRED_GATES.issubset(set(required))
        or len(set(required)) != len(required)
        or not results
    ):
        return False
    try:
        validated = [
            GateResult.model_validate(r.model_dump(mode="python")) for r in results
        ]
        if len({r.name for r in validated}) != len(validated):
            return False
        index = {r.name: r for r in validated}
        selected = [index[name] for name in required]
        if (
            any(r.checker_hash != CHECKER_HASH for r in selected)
            or len({(r.input_hash, r.criteria_hash, r.checker_hash) for r in selected})
            != 1
        ):
            return False
        return all(r.status == "pass" and r.evidence_refs for r in selected)
    except (ValueError, KeyError, TypeError):
        return False


CHECKER_HASH = canonical_hash(Path(__file__).read_bytes())
