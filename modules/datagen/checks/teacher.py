from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Literal

from pydantic import JsonValue, model_validator

from modules.datagen.runtime.rendering.jobs import NativeNameProjection
from modules.datagen.contracts.job_runtime import CandidateCheck
from modules.datagen.graphs.jobs import JobChecker
from modules.datagen.graphs.jobs import checker_input
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import Nonempty
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash
import modules.datagen.checks.thinking.fidelity as F
import modules.datagen.checks.thinking.grounding as G
import modules.datagen.checks.thinking.meta as M
import modules.datagen.checks.thinking.step as S
import modules.datagen.checks.thinking.temporal as T
from modules.datagen.agents.prompts.rules import THINKING_HINTS_V8
from modules.datagen.checks.thinking.hint_leak import CLOSING_SENTENCES

from modules.datagen.agents.prompts.packs.visibility import (
    PACK_MARKER,
    PromptAttachment,
    checker_public_prefix,
)

CHECKER_ID = "teacher_selection.v1"


HINT_TALK = re.compile(


    r"\bper the note\b|\bnote format\b|\b(?:speech|review|free-?text|language|checklist|email) note\b|\bsolution writer\b",
    re.I,
)


def parallel_talk(reasoning: str, visible: str) -> list[str]:
    low = (visible or "").lower()
    return [m.group(0) for m in PARALLEL_TALK.finditer(reasoning or "") if m.group(0).lower() not in low]


def closing_sentence(reasoning: str) -> str:
    parts = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", (reasoning or "").strip()) if x.strip()]
    return parts[-1] if parts else ""


_REPLY_WORD = re.compile(r"\b(?:reply|respond|response|answer|finish)\b|\bkeep (?:it )?(?:short|brief)\b", re.I)


def is_closing_template(sentence: str) -> bool:
    if not sentence or not _REPLY_WORD.search(sentence) or len(sentence) > 120:
        return False
    return len(_CLOSING_FILLER.sub(" ", sentence).split()) <= 2


_REPLY_CONTENT = re.compile(r"\breply\s+(?:that\s+(?P<clause>.+)|with\s+(?P<topic>[^:]+):\s*(?P<value>.+))$", re.I)
_CLOSING_WORD = re.compile(r"[^\W_]+")
_STYLE_TOPIC = re.compile(
    r"\b(?:tone|style|wording|phrasing|voice|language|manner|format|register|words|sentences?)\b", re.I
)


def _grounded_reply_content(sentence: str, last_user: str, results: list[str]) -> bool:

    match = _REPLY_CONTENT.search(sentence)
    if match is None:
        return False

    def words(text):
        return _CLOSING_WORD.findall(text.casefold())

    sources = [last_user or "", *G.result_evidence(results)[2]]
    units = [words(part) for source in sources for part in re.split(r"(?<=[.!?])\s+|\n+", source)]

    def contains(unit, phrase):
        return bool(phrase) and (" " + " ".join(phrase) + " ") in (" " + " ".join(unit) + " ")

    clause = match.group("clause")
    if clause is not None:
        if _STYLE_TOPIC.search(clause):
            return False
        phrase = words(clause)
        anaphoric = phrase[:1] == ["it"]
        if anaphoric:
            phrase = phrase[1:]
        return len(phrase) >= (2 if anaphoric else 3) and any(contains(unit, phrase) for unit in units)
    topic = match.group("topic")
    if _STYLE_TOPIC.search(topic):
        return False
    anchors = set(words(_CLOSING_FILLER.sub(" ", topic)))
    value = words(match.group("value"))
    return bool(anchors) and any(anchors.intersection(unit) and contains(unit, value) for unit in units)


def hint_talk(reasoning: str, visible: str) -> list[str]:
    low = (visible or "").lower()
    return [m.group(0) for m in HINT_TALK.finditer(reasoning or "") if m.group(0).lower() not in low]


def protocol_terms(reasoning: str, visible: str) -> list[str]:

    low = (visible or "").lower()
    out = []
    for m in PROTOCOL.finditer(reasoning or ""):
        term = m.group(0).lower()
        ctx = reasoning[max(0, m.start() - 30) : m.end() + 30]
        if term in low or term == "evidence":
            continue
        if term == "gold" and _GOLD_DOMAIN.search(ctx) and not _GOLD_LABEL.search(ctx):
            continue
        if term == "teacher" and _TEACHER_DOMAIN.search(low):
            continue
        out.append(term)
    return out


def eval_talk(reasoning: str, visible: str) -> list[str]:
    low = (visible or "").lower()
    return [m.group(0) for m in EVAL_TALK.finditer(reasoning or "") if m.group(0).lower() not in low]


IDLIKE = re.compile(
    r"\b(?=[A-Za-z0-9_\-]*[A-Za-z])(?=[A-Za-z0-9_\-]*\d)[A-Za-z][A-Za-z0-9]*(?:[_\-][A-Za-z0-9]+)+\b"
    r"|\b[a-z]+\d+[a-z0-9]*\b"
)


class GoldCall(Contract):
    name: Nonempty
    arguments: dict[str, JsonValue]


class TeacherSelectionReference(Contract):


    schema_version: Literal["1"] = "1"
    key: Nonempty
    sample_id: Nonempty
    step_index: int
    mode: Literal["temporal", "fidelity", "v8"]
    behaviour: Nonempty
    gold: GoldCall | None
    later_gold: tuple[GoldCall, ...] | None = (
        None
    )
    kind: Literal["call", "ask", "stop", "no_call"] | None = (
        None
    )
    hidden_words: tuple[
        str, ...
    ] = ()


    language_policy: Literal["vietnamese", "natural", "english"] = "vietnamese"

    prompt_attachment: PromptAttachment | None = (
        None
    )

    @model_validator(mode="after")
    def compatible_prompt_attachment(self):
        if self.prompt_attachment is not None:
            receipt = self.prompt_attachment.receipt
            if (
                self.mode != "v8"
                or self.kind is None
                or receipt.thinking_register != "v84_vi"
            ):
                raise ValueError(
                    "custom V8 packs require an explicit Vietnamese V8 step reference"
                )
            if receipt.role not in ("solver", "enrich_thinker"):
                raise ValueError(
                    "author/reviewer instructions cannot be a solver prompt attachment"
                )
        return self


class SelectionVerdict(Contract):
    passed: bool
    reasons: tuple[Nonempty, ...]
    tier: str | None
    parallel: int
    sft_arguments: dict[str, JsonValue] | None
    selection_reason: str
    temporal_status: str
    temporal_observed: str


def _selection_code(reason: str) -> str:

    for prefix, code in (
        ("extra argument", "extra_argument"),
        ("different tool", "different_tool"),
        ("no tool call", "no_call"),
        ("parallel call", "parallel_mismatch"),
        ("arguments are not JSON", "arguments_not_json"),
        ("missing argument", "missing_argument"),
        ("fuzzy", "fuzzy_below_threshold"),
    ):
        if reason.startswith(prefix):
            return "selection_" + code
    if "tool calls (expected" in reason:
        return "selection_multi_call"
    if reason.endswith("differs from gold"):
        return "selection_argument_differs"
    return "selection_fidelity_not_written"


def _source_tool_name_arg(projection, arguments):

    try:
        args = json.loads(arguments) if isinstance(arguments, str) else arguments
    except (TypeError, ValueError):
        return arguments
    if isinstance(args, dict) and isinstance(args.get("tool_name"), str):
        try:
            source = projection.source_name(args["tool_name"])
        except ValueError:
            return arguments
        if source != args["tool_name"]:
            return json.dumps({**args, "tool_name": source}, ensure_ascii=False)
    return arguments


def validate_teacher_prompt(*, tools, messages, reference, live=False):

    attachment = reference.prompt_attachment
    marked = any(PACK_MARKER in str(m.get("content") or "") for m in messages)
    if attachment is None:
        if marked:
            raise ValueError(
                "prompt-pack marker requires a local visibility attachment"
            )
        return messages
    if live and attachment.receipt.consumer_contract != "maintained_teacher_step_v8":
        raise ValueError("preview-only prompt packs cannot be dispatched")
    reference.compatible_prompt_attachment()
    return checker_public_prefix(messages, tools, attachment)


def v8_extra_reasons(reasoning: str, visible: str, content: str = "", calls=()) -> list[str]:

    out = []
    if TOOL_MARKUP.search(content or "") and not calls:
        out.append("tool_call_as_text")
    if protocol_terms(reasoning, visible):
        out.append("protocol_words")
    if eval_talk(reasoning, visible):
        out.append("eval_talk")
    if hint_talk(reasoning, visible):
        out.append("hint_talk")
    if parallel_talk(reasoning, visible):
        out.append("parallel_talk")
    return out


def source_digest(raw: bytes) -> str:

    return canonical_hash(raw.replace(b"\r\n", b"\n"))


@dataclass(frozen=True)
class TeacherSelectionChecker:
    ledger: object
    references: dict[str, TeacherSelectionReference]

    def __post_init__(self):
        object.__setattr__(self, "references", MappingProxyType(dict(self.references)))

    @property
    def checker_hash(self) -> str:
        return selection_checker_hash(self.references)

    def port(self) -> JobChecker:
        return JobChecker(self.checker_hash, self.check, self.validate_packet)

    def validate_packet(self, packet) -> None:

        reference = self.references.get(packet.job_id)
        if reference is None:
            raise ValueError("teacher_reference_missing")
        validate_teacher_prompt(
            tools=packet.tools, messages=packet.messages, reference=reference, live=True
        )
