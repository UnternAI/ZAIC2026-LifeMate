from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Literal
from typing import Protocol
from pydantic import JsonValue
from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import CompatibilityRunReceipt
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import Digest
from modules.datagen.contracts.core import ToolCall
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.checks.engine import strict_json
import modules.datagen.contracts.schema_dialect as dialect
from modules.datagen.runtime.rendering.renderer import RendererPin
from modules.datagen.runtime.rendering.renderer import SFTRow
from modules.datagen.runtime.rendering.renderer import render_attempt
from modules.datagen.runtime.rendering.renderer import RenderError
from modules.datagen.runtime.rendering.renderer import canonical_bytes
from modules.datagen.runtime.rendering.renderer import canonical_hash

Mode = Literal["student_reasoning", "base_reasoning", "student_no_prefix"]


class CompatibilityError(ValueError):
    def __init__(self, message, code="strict_raw_parse"):
        self.code = code
        super().__init__(code + ": " + message)


class ParsedAction(Contract):
    calls: tuple[ToolCall, ...]
    content: str


def _coerce(text, schema):
    t = schema.get("type")
    v = text.strip("\n")
    s = v.strip()
    if t == "string":
        return v
    if t == "integer":
        if not re.fullmatch(r"-?\d+", s):
            raise CompatibilityError("noncanonical integer scalar")
        return int(s)
    if t == "number":
        value = strict_json(s)
        if type(value) not in (int, float):
            raise CompatibilityError("invalid number scalar")
        return value
    if t == "boolean":
        if s.lower() in ("true", "1", "yes"):
            return True
        if s.lower() in ("false", "0", "no"):
            return False
        raise CompatibilityError("invalid boolean scalar")
    if t in ("object", "array", "null"):
        return strict_json(s)
    raise CompatibilityError("missing or unsupported scalar type")


class RowBinding(Contract):
    row_hash: Digest
    target_hash: Digest
    renderer_hash: Digest
    student_model_hash: Digest
    base_model_hash: Digest
    reasoning_prefix_hash: Digest
    diagnostic_prefix_hash: Digest


class BindingData(Contract):
    rows: tuple[RowBinding, ...]
    episode_hash: Digest
    renderer_hash: Digest
    tokenizer_hash: Digest
    diagnostic_forced_close: bool = False


class CompatibilityModeConfig(Contract):


    student_model_hash: Digest
    base_model_hash: Digest
    diagnostic_forced_close: bool = False


@dataclass(frozen=True)
class BindingManifest:
    data: BindingData
    pin: RendererPin
    evidence_ref: ArtifactRef
    capture_verifier: object = None
    mode_config: CompatibilityModeConfig | None = None

    @property
    def ledger(self):
        return self.pin.ledger


class RawStudentOutput(Contract):
    run_id: str
    mode: Mode
    row_hash: Digest
    target_hash: Digest
    model_hash: Digest
    renderer_hash: Digest
    supplied_prefix_hash: Digest
    raw_output: ArtifactRef | None
    dispatched: bool
    response_complete: bool
    delivery: Literal[
        "reserved",
        "dispatch_started",
        "response_captured",
        "confirmed_not_sent",
        "delivery_unknown",
    ]
    termination: Literal["stop", "length", "error", "empty", "unsent"]
    forced_close: bool = False
    injected_suffix: str | None = None
    repair_used: bool = False


class CompatibilityReport(Contract):
    student_compatible: bool
    live_certified: bool
    episode_hash: Digest
    binding_hash: Digest
    receipts: tuple[CompatibilityRunReceipt, ...]
    reason_codes: tuple[str, ...]
    evidence_refs: tuple[ArtifactRef, ...]


def _rebuild_rows(rows, pin):
    if not rows:
        raise CompatibilityError("full nonempty episode required")
    identities = {
        (r.attempt_id, r.case_hash, r.recipe_hash, r.turn_count) for r in rows
    }
    if len(identities) != 1 or tuple(r.turn_index for r in rows) != tuple(
        range(rows[0].turn_count)
    ):
        raise CompatibilityError("partial, mixed or reordered episode")
    attempts = [
        r.attempt
        for r in pin.ledger.records("attempt")
        if r.attempt.attempt_id == rows[0].attempt_id
    ]
    if len(attempts) != 1:
        raise CompatibilityError("immutable attempt unavailable")
    try:
        rebuilt = render_attempt(attempts[0], pin)
    except RenderError as exc:
        raise CompatibilityError(str(exc)) from exc
    if canonical_bytes(rows) != canonical_bytes(rebuilt):
        raise CompatibilityError("row differs from exact immutable reconstruction")
    return attempts[0], rebuilt


class StudentCaptureVerifier(Protocol):


    def verify(self, output: RawStudentOutput, expected: dict, ledger) -> bool: ...


def _binding_data(rows, attempt, pin, config):
    return BindingData(
        rows=tuple(
            RowBinding(
                row_hash=r.row_hash,
                target_hash=r.target_hash,
                renderer_hash=r.renderer_hash,
                student_model_hash=config.student_model_hash,
                base_model_hash=config.base_model_hash,
                reasoning_prefix_hash=canonical_hash(r.thinking_prefix.encode()),
                diagnostic_prefix_hash=canonical_hash(r.prompt.encode()),
            )
            for r in rows
        ),
        episode_hash=canonical_hash(attempt),
        renderer_hash=pin.renderer_hash,
        tokenizer_hash=pin.tokenizer_hash,
        diagnostic_forced_close=config.diagnostic_forced_close,
    )


def _reconstruct_binding(
    rows,
    pin,
    *,
    student_model_hash,
    base_model_hash,
    diagnostic_forced_close=False,
    capture_verifier=None,
):
    attempt, rows = _rebuild_rows(rows, pin)
    for row in rows:
        expected = ParsedAction(
            calls=tuple(ToolCall.model_validate(c) for c in row.calls),
            content=row.reply.strip(),
        )
        if canonical_bytes(parse_action(row.action, row.catalog)) != canonical_bytes(
            expected
        ):
            raise CompatibilityError(
                "template/parser cannot preserve original typed decision"
            )
    config = CompatibilityModeConfig(
        student_model_hash=student_model_hash,
        base_model_hash=base_model_hash,
        diagnostic_forced_close=diagnostic_forced_close,
    )
    data = _binding_data(rows, attempt, pin, config)
    return BindingManifest(
        data=data,
        pin=pin,
        evidence_ref=_artifact_ref(canonical_bytes(data)),
        capture_verifier=capture_verifier,
        mode_config=config,
    )


def bind_rows(
    rows,
    pin,
    *,
    student_model_hash,
    base_model_hash,
    diagnostic_forced_close=False,
    capture_verifier=None,
):
    manifest = _reconstruct_binding(
        rows,
        pin,
        student_model_hash=student_model_hash,
        base_model_hash=base_model_hash,
        diagnostic_forced_close=diagnostic_forced_close,
        capture_verifier=capture_verifier,
    )
    pin.ledger.put_artifact(canonical_bytes(manifest.data))
    return manifest


def expected_run(row, binding, mode):
    if mode not in MODES:
        raise CompatibilityError("unknown mode")
    matches = [r for r in binding.data.rows if r.row_hash == row.row_hash]
    if len(matches) != 1:
        raise CompatibilityError("row missing from binding")
    member = matches[0]
    fields = dict(
        mode=mode,
        row_hash=member.row_hash,
        target_hash=member.target_hash,
        renderer_hash=member.renderer_hash,
        model_hash=member.base_model_hash
        if mode == "base_reasoning"
        else member.student_model_hash,
        supplied_prefix_hash=member.diagnostic_prefix_hash
        if mode == "student_no_prefix"
        else member.reasoning_prefix_hash,
    )
    return {
        "run_id": canonical_hash({"binding": canonical_hash(binding.data), **fields}),
        **fields,
    }
