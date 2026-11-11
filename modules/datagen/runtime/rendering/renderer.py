from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from dataclasses import replace
from datetime import datetime
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Annotated
from typing import Literal
from zoneinfo import ZoneInfo
from pydantic import BaseModel
from pydantic import Field
from pydantic import JsonValue
from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import CaseVersion
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import Digest
from modules.datagen.contracts.core import SolverAttempt
from modules.datagen.contracts.core import canonical_bytes as _canonical_bytes
from modules.datagen.contracts.core import canonical_hash as _canonical_hash
from modules.datagen.runtime.execution import Observation
from modules.datagen.runtime.execution import ResultProjection
from modules.datagen.runtime.rendering.visibility import project_solver
from modules.datagen.checks.engine import ExternalProof
from modules.datagen.checks.engine import strict_json
from modules.datagen.contracts.schema_dialect import parser_identity


def _json_tree(value):
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (tuple, list)):
        return [_json_tree(v) for v in value]
    if isinstance(value, dict):
        return {k: _json_tree(v) for k, v in value.items()}
    return value


def canonical_bytes(value):
    return _canonical_bytes(_json_tree(value))


def canonical_hash(value):
    return _canonical_hash(_json_tree(value))


class RenderError(ValueError):
    pass


def native_bytes(value):

    return json.dumps(_json_tree(value), ensure_ascii=False, allow_nan=False).encode(
        "utf-8"
    )


def read_native(ledger, ref):
    raw = ledger.read_artifact(ref)
    value = strict_json(raw)
    if (
        canonical_hash(raw) != ref.sha256
        or len(raw) != ref.size_bytes
        or native_bytes(value) != raw
    ):
        raise RenderError("exact native ordered JSON evidence required")
    return value


def verify_catalog(case, ledger):
    if case.catalog_order_ref is None:
        raise RenderError("original catalog order evidence unavailable")
    catalog = read_native(ledger, case.catalog_order_ref)
    if canonical_bytes(catalog) != canonical_bytes(case.catalog):
        raise RenderError("ordered catalog differs from case")
    return _catalog_sequence(case, catalog)


RULES_V2US = RULES_V2.replace(_V2_HEAD, USER_SPEECH_NOTE)

RULES_BY_NAME = {"v2": RULES_V2, "v2us": RULES_V2US}


def render_prompt(tok, messages, tools):
    return tok.apply_chat_template(
        messages,
        tools=tools,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=True,
    )


def render_target(tok, messages, tools, content, calls, reasoning):

    prompt = render_prompt(tok, messages, tools)
    full = tok.apply_chat_template(
        messages + [assistant_message(content, calls, reasoning or "")],
        tools=tools,
        add_generation_prompt=False,
        tokenize=False,
        enable_thinking=True,
    )
    marker = "<think>\n"
    if not prompt.endswith(marker) or not full.startswith(prompt[: -len(marker)]):
        raise RenderError("chat template does not extend exact keep prompt")
    tail = full[len(prompt) - len(marker) :]
    if not tail.startswith(marker):
        raise RenderError("unexpected assistant thinking prefix")
    return tail[len(marker) :].rstrip("\n")


_LOADER_AUTHORITY = object()


@dataclass(frozen=True)
class RendererPin:
    ledger: object
    tokenizer: object
    rules: Literal["v2", "v2us"] = "v2"
    result_limit: int = 3000
    max_context: int = 16384
    max_reasoning: int = 512
    test_only: bool = False
    tokenizer_files: tuple[tuple[str, str], ...] = ()
    tokenizer_root: Path | None = None
    tokenizer_runtime: tuple[tuple[str, str], ...] = ()
    template_hash: str = ""
    _authority: object = None

    def __post_init__(self):
        if (
            self.rules not in RULES_BY_NAME
            or not 1 <= self.max_context <= 16384
            or self.result_limit < 1
            or self.max_reasoning < 1
        ):
            raise RenderError("unsupported renderer configuration or token limits")

    @property
    def tokenizer_hash(self):
        return canonical_hash(
            {"files": self.tokenizer_files, "runtime": self.tokenizer_runtime}
        )

    @property
    def renderer_hash(self):
        return canonical_hash(
            {
                "implementation": canonical_hash(Path(__file__).read_bytes()),
                "action_parser_hash": parser_identity(),
                "sources": SOURCE_HASHES,
                "rules": self.rules,
                "result_limit": self.result_limit,
                "max_context": self.max_context,
                "max_reasoning": self.max_reasoning,
                "app_block": True,
                "keep_mode": "all",
                "compression": 0,
                "examples": "",
                "template_hash": self.template_hash
                or canonical_hash(str(self.tokenizer.chat_template).encode()),
            }
        )

    @property
    def certifying(self):
        try:
            self.verify_pin()
            return not self.test_only and self._authority is _LOADER_AUTHORITY
        except (RenderError, OSError):
            return False

    def verify_pin(self):
        template = str(self.tokenizer.chat_template).encode()
        if self.test_only:
            return
        if (
            self._authority is not _LOADER_AUTHORITY
            or not self.tokenizer_root
            or not self.tokenizer_files
        ):
            raise RenderError(
                "real offline tokenizer loader and exact byte manifest required"
            )
        if canonical_hash(template) != self.template_hash:
            raise RenderError("tokenizer template changed")
        for relative, digest in self.tokenizer_files:
            path = self.tokenizer_root / relative
            if (
                path.resolve().parent != self.tokenizer_root.resolve()
                or canonical_hash(path.read_bytes()) != digest
            ):
                raise RenderError("tokenizer bytes changed or escaped pinned directory")
        for package, expected in self.tokenizer_runtime:
            if version(package) != expected:
                raise RenderError("tokenizer runtime version changed")
        recipe = self.ledger.plan.recipe
        if (
            recipe.tokenizer_hash != self.tokenizer_hash
            or recipe.renderer_hash != self.renderer_hash
            or recipe.parameters.get("action_parser_hash") != parser_identity()
        ):
            raise RenderError("tokenizer/renderer differs from frozen recipe")

    def project_result(self, call, raw):
        text = dump_result(raw, self.result_limit)
        return ResultProjection(
            result=text,
            truncated=len(json.dumps(raw, ensure_ascii=False)) > self.result_limit,
            renderer_hash=self.renderer_hash,
        )


def load_pinned_tokenizer(
    *,
    ledger,
    root: Path,
    files: tuple[tuple[str, str], ...],
    runtime: tuple[tuple[str, str], ...],
    template_hash: str,
    **config,
):

    root = Path(root).resolve()
    required = {"tokenizer.json", "tokenizer_config.json"}
    if not required.issubset(dict(files)) or not {
        "transformers",
        "tokenizers",
    }.issubset(dict(runtime)):
        raise RenderError("complete tokenizer file/runtime pins required")

    present = {
        p.name
        for p in root.iterdir()
        if p.is_file()
        and (
            p.name.startswith(
                (
                    "tokenizer",
                    "special_tokens",
                    "added_tokens",
                    "vocab",
                    "merges",
                    "chat_template",
                )
            )
            or p.name == "config.json"
        )
    }
    if present != set(dict(files)) or len(dict(files)) != len(files):
        raise RenderError("tokenizer manifest is incomplete or ambiguous")
    for name, digest in files:
        if (
            Path(name).name != name
            or canonical_hash((root / name).read_bytes()) != digest
        ):
            raise RenderError("tokenizer byte pin mismatch")
    for package, expected in runtime:
        if version(package) != expected:
            raise RenderError("runtime pin mismatch")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(root), local_files_only=True, trust_remote_code=False
    )
    return RendererPin(
        ledger=ledger,
        tokenizer=tok,
        tokenizer_root=root,
        tokenizer_files=files,
        tokenizer_runtime=runtime,
        template_hash=template_hash,
        _authority=_LOADER_AUTHORITY,
        **config,
    )


Mask = Annotated[int, Field(strict=True, ge=0, le=1)]


class SFTRow(Contract):
    row_id: str
    attempt_id: str
    case_hash: Digest
    recipe_hash: Digest
    turn_index: int
    turn_count: int
    initial_packet_hash: Digest
    visible_packet_hash: Digest
    renderer_hash: Digest
    tokenizer_hash: Digest
    segments: tuple[tuple[str, Mask], ...]
    messages: tuple[dict[str, JsonValue], ...]
    tools: tuple[dict[str, JsonValue], ...]
    catalog: tuple[dict[str, JsonValue], ...]
    reasoning: str
    reply: str
    calls: tuple[dict[str, JsonValue], ...]
    context_tokens: int
    evidence_refs: tuple[ArtifactRef, ...]

    @property
    def prompt(self):
        return self.segments[0][0]

    @property
    def target(self):
        return "".join(text for text, _ in self.segments[1:])

    @property
    def target_hash(self):
        return canonical_hash(self.target.encode())

    @property
    def row_hash(self):
        return canonical_hash(self)

    @property
    def thinking_prefix(self):
        head, sep, tail = self.target.partition("</think>")
        if not sep or not tail.startswith("\n\n"):
            raise RenderError("invalid thinking close")
        return self.prompt + head + sep + "\n\n"

    @property
    def action(self):
        return self.target[len(self.thinking_prefix) - len(self.prompt) :]


def _segments(prompt, target, reasoning):
    if reasoning:
        return ((prompt, 0), (target, 1))
    head, sep, action = target.partition("</think>")
    if head.strip() or not sep:
        raise RenderError("empty reasoning did not render empty thinking")
    return ((prompt, 0), (head + sep, 0), (action, 1))


def validate_row(row, pin):
    row = SFTRow.model_validate(row.model_dump(mode="python"))
    pin.verify_pin()
    if (
        row.renderer_hash != pin.renderer_hash
        or row.tokenizer_hash != pin.tokenizer_hash
    ):
        raise RenderError("row renderer/tokenizer mismatch")
    messages = copy.deepcopy(list(row.messages))
    tools = copy.deepcopy(list(row.tools))
    prompt = render_prompt(pin.tokenizer, messages, tools)
    calls = [(c["name"], c["arguments"]) for c in row.calls]
    target = render_target(
        pin.tokenizer, messages, tools, row.reply, calls, row.reasoning
    )
    if canonical_bytes(row.segments) != canonical_bytes(
        _segments(prompt, target, row.reasoning)
    ):
        raise RenderError("prompt/target/masks do not match exact template")
    tokens = len(pin.tokenizer.encode(prompt + target, add_special_tokens=False))
    if (
        row.context_tokens != tokens
        or tokens > pin.max_context
        or len(pin.tokenizer.encode(row.reasoning, add_special_tokens=False))
        > pin.max_reasoning
    ):
        raise RenderError("context or original thinking exceeds frozen token budget")
    return row


class RenderProofPort:


    def __init__(self, pin):
        self.pin = pin

    def verify(self, case, attempt, criteria, ledger):
        try:
            from modules.datagen.runtime.storage.ledger import HistoricalEvidence

            bound = ledger is self.pin.ledger or (
                type(ledger) is HistoricalEvidence
                and ledger.is_bound_to(self.pin.ledger)
            )
            if (
                not bound
                or case.case_hash != attempt.case_hash
                or not self.pin.certifying
            ):
                raise RenderError(
                    "real pinned offline tokenizer/parity evidence unavailable"
                )
            rows = render_attempt(attempt, replace(self.pin, ledger=ledger))
            from modules.datagen.checks.student import parse_action
            from modules.datagen.checks.student import ParsedAction
            from modules.datagen.contracts.core import ToolCall

            for row in rows:
                expected = ParsedAction(
                    calls=tuple(ToolCall.model_validate(c) for c in row.calls),
                    content=row.reply.strip(),
                )
                if canonical_bytes(
                    parse_action(row.action, row.catalog)
                ) != canonical_bytes(expected):
                    raise RenderError(
                        "native template/parser changed the original typed action"
                    )
            ref = ledger.put_artifact(
                canonical_bytes(
                    {
                        "case_hash": case.case_hash,
                        "attempt_hash": canonical_hash(attempt),
                        "criteria_hash": canonical_hash(criteria),
                        "renderer_hash": self.pin.renderer_hash,
                        "action_parser_hash": parser_identity(),
                        "tokenizer_hash": self.pin.tokenizer_hash,
                        "source_hashes": SOURCE_HASHES,
                        "row_hashes": [r.row_hash for r in rows],
                        "context_tokens": [r.context_tokens for r in rows],
                        "tokenizer_files": self.pin.tokenizer_files,
                        "runtime": self.pin.tokenizer_runtime,
                    }
                )
            )
            return ExternalProof(
                status="pass",
                reason_codes=("exact_keep_render_and_tokens",),
                evidence_refs=(ref,),
            )
        except (ValueError, OSError, KeyError, TypeError) as exc:
            ref = ledger.put_artifact(
                canonical_bytes(
                    {
                        "render_unavailable": str(exc),
                        "attempt_hash": canonical_hash(attempt),
                    }
                )
            )
            return ExternalProof(
                status="unknown",
                reason_codes=("exact_render_unavailable",),
                evidence_refs=(ref,),
            )


class HistoryResultProof(Contract):
    history_index: int
    result_index: int
    raw_result_ref: ArtifactRef
    raw_text_ref: ArtifactRef
    retained_hash: Digest
    truncated: bool


class HistoryProjectionProof(Contract):
    original_history_ref: ArtifactRef
    original_history_text_ref: ArtifactRef | None = None
    original_history_hash: Digest
    retained_history_hash: Digest
    renderer_hash: Digest
    results: tuple[HistoryResultProof, ...]


def _history_results(history):
    entries = []
    for index, turn in enumerate(history):
        calls = turn.get("tool_calls") or []
        results = turn.get("tool_results") or []
        if len(calls) != len(results):
            raise RenderError("history call/result counts differ")
        if results and turn.get("role") != "assistant":
            raise RenderError("tool history requires assistant role")
        for j, result in enumerate(results):
            entries.append((index, j, result))
    return entries


def require_unpersisted(case, pin):

    ledger = pin.ledger
    if any(
        r.case.slot_id == case.slot_id and r.case.case_version == case.case_version
        for r in ledger.records("case")
    ):
        raise RenderError("history cannot be rewritten after case persistence")
    if any(r.attempt.slot_id == case.slot_id for r in ledger.records("attempt")):
        raise RenderError("history cannot be rewritten after a live attempt")


    if ledger.has_slot_dispatches(case.slot_id):
        raise RenderError("preparation cannot recapture a dispatch-consumed slot")
    if (
        ledger.has_attempt_checkpoints(case.slot_id)
        or case.slot_id in ledger.latest_dispositions()
    ):
        raise RenderError(
            "history cannot be rewritten after an initial checkpoint or disposition"
        )
