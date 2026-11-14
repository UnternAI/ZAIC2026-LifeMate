from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any
from typing import Callable
from typing import Collection
from typing import Mapping

from modules.datagen.contracts.native import GateResult
import modules.datagen.checks.thinking.language as L
from modules.datagen.checks.thinking.language import (
    LANGUAGE_POLICY_VERSION,
    check_language,
    english_sentences,
)
from modules.datagen.checks.episode import ASK
from modules.datagen.checks.episode import GateCtx
from modules.datagen.checks.episode import TurnCtx
from modules.datagen.checks.episode import kind_of
from modules.datagen.checks.episode import make_result
from modules.datagen.checks.episode import tool_map
from modules.datagen.checks.episode import trained_turns
from modules.datagen.checks.episode import unknown
from modules.datagen.checks.episode.textutil import CJK
from modules.datagen.checks.episode.textutil import contains_term
from modules.datagen.checks.episode.textutil import has_number
from modules.datagen.checks.episode.textutil import id_shape
from modules.datagen.checks.episode.textutil import norm
from modules.datagen.checks.episode.textutil import ref_values
from modules.datagen.checks.episode.textutil import result_ids
from modules.datagen.checks.episode.textutil import visible_text

STOP_NOTE_FACTOR = 1.5


ENGLISH_FRAME = "english_frame.v1"
META_RE = re.compile(
    r"\b(gold|label|teacher|training|blueprint|harness|gate|rubric|scoring)\b", re.I
)
WIRE_RE = re.compile(r"\b[a-z][a-z0-9]*__[a-z0-9_]+\b")
ID_TOKEN = re.compile(
    r"(?<![\w.])[A-Za-z]+(?:[_-][A-Za-z0-9]+)*[_-]\d[A-Za-z0-9]*(?!\w)"
)


@dataclass(frozen=True)
class StepInfo:


    round: int
    note: str | None
    is_stop: bool
    visible: str
    shape_ids: frozenset[
        str
    ]
    catalog_text: str
    call_name: str | None = None
    last_user: str | None = None


def english_frame(cfg: Any) -> bool:

    return getattr(cfg, "language_policy", None) == ENGLISH_FRAME


def _english(ctx: Any) -> bool:

    return english_frame(getattr(ctx, "cfg", None))


def policy_version(cfg: Any) -> str:

    return ENGLISH_FRAME if english_frame(cfg) else LANGUAGE_POLICY_VERSION


def step_kind(s: StepInfo) -> str:

    if s.is_stop:
        return "stop"
    return "ask" if s.call_name == ASK else "call"


def catalog_text(tools: Mapping[str, dict]) -> str:
    return json.dumps(list(tools.values()), ensure_ascii=False).casefold()


def _tool_message_ids(messages: list[dict]) -> set[str]:
    out: set[str] = set()
    for m in messages:
        if m.get("role") == "tool" and isinstance(m.get("content"), str):
            try:
                out |= result_ids(json.loads(m["content"]))
            except ValueError:
                pass
    return out


def step_from_capture(
    capture: Any,
    note: str | None,
    is_stop: bool,
    tools: Mapping[str, dict],
    extra_ids: Collection[str] = (),
    call_name: str | None = None,
) -> StepInfo:
    text = visible_text(capture.messages)
    ids = (
        _tool_message_ids(capture.messages)
        | set(ID_TOKEN.findall(text))
        | set(extra_ids)
    )
    return StepInfo(
        capture.round,
        note,
        is_stop,
        text,
        frozenset(ids),
        catalog_text(tools),
        call_name,
        next((m.get("content") for m in reversed(capture.messages) if m.get("role") == "user"), None),
    )


def core_len(s: StepInfo, ctx: GateCtx) -> str | None:
    if not s.note or not s.note.strip():
        return "missing_note"
    if _english(ctx):
        return _english_len(s, ctx)
    limit = ctx.cfg.note_max_words * (STOP_NOTE_FACTOR if s.is_stop else 1)
    n = len(s.note.split())
    if n > limit:
        return f"too_long:{n}w"
    if (
        ctx.token_count is not None
        and ctx.token_count(s.note) > ctx.cfg.think_max_tokens
    ):
        return "over_token_cap"
    return None


def _english_len(s: StepInfo, ctx: GateCtx) -> str | None:

    note = s.note.strip()
    kind = step_kind(s)
    if len(note) > L.ENGLISH_MAX_CHARS_BY_KIND[kind]:
        return f"too_long_v75:{kind}:{len(note)}c"
    if (
        ctx.token_count is not None
        and ctx.token_count(s.note) > ctx.cfg.think_max_tokens
    ):
        return "over_token_cap"
    return None


def core_register(s: StepInfo, ctx: GateCtx) -> str | None:
    if not s.note:
        return "missing_note"
    if CJK.search(s.note):
        return "cjk"
    if _english(ctx):
        if not L.is_english(s.note):
            return "not_english"
        if L.language_talk(s.note, s.visible, last_user=s.last_user):
            return "language_talk"
        return None
    if check_language(s.note).status == "fail":
        return "not_vietnamese"
    if english_sentences(s.note):
        return "english_sentence"
    return None


def core_meta(s: StepInfo, ctx: GateCtx) -> str | None:
    seen = None
    for m in META_RE.finditer(s.note or ""):
        word = m.group(1).casefold()
        if word in s.catalog_text:
            continue
        if seen is None:
            seen = (s.visible or "").casefold()
        if word in seen or any(vi in seen for vi in META_THINGS.get(word, ())):
            continue
        return f"meta_word:{word}"
    return None


def core_wire(s: StepInfo, ctx: GateCtx) -> str | None:
    note = s.note or ""
    if ctx.wire_names:
        hit = next(
            (
                w
                for w in sorted(ctx.wire_names)
                if re.search(rf"(?<!\w){re.escape(w)}(?!\w)", note)
            ),
            None,
        )
    else:
        m = WIRE_RE.search(note)
        hit = m.group(0) if m else None
    return f"wire_name:{hit}" if hit else None


def core_id(s: StepInfo, ctx: GateCtx) -> str | None:
    seen = norm(s.visible)
    for pat in {id_shape(i) for i in s.shape_ids if re.search(r"\d", i)}:
        for tok in pat.findall(s.note or ""):
            if not contains_term(seen, tok):
                return f"unseen_id:{tok}"
    return None


def _steps(rollout: Any, tools: Mapping[str, dict]) -> list[StepInfo]:
    caps = {c.round: c for c in rollout.captures}
    all_ids = set().union(
        *(result_ids(t.result) for t in rollout.turns if t.result is not None)
    )
    return [
        step_from_capture(
            caps[t.round],
            t.note,
            t.call is None,
            tools,
            all_ids,
            call_name=(t.call or {}).get("name"),
        )
        for t in trained_turns(rollout)
        if t.round in caps
    ]


def _key_values(call: dict, result: dict, schema: dict) -> list[Any]:
    props = (schema.get("parameters") or {}).get("properties") or {}
    vals: list[Any] = list(ref_values(schema, call.get("arguments") or {})) + sorted(
        result_ids(result)
    )
    for k, v in (call.get("arguments") or {}).items():
        if (
            (props.get(k) or {}).get("x-match") != "fuzzy"
            and isinstance(v, (str, int, float))
            and not isinstance(v, bool)
        ):
            vals.append(v)
    return vals


def executed_writes(rollout: Any, tools: Mapping[str, dict]) -> list[Any]:

    return [
        t
        for t in rollout.turns
        if t.call
        and t.call.get("name") != ASK
        and kind_of(tools, t.call["name"]) == "write"
        and t.result is not None
        and t.result.get("ok") is not False
    ]


def _mentions(note: str, value: Any) -> bool:
    if isinstance(value, (int, float)):
        return has_number(float(value), note) or contains_term(note, str(value))
    return contains_term(note, str(value))
