from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from modules.datagen.contracts.native import GateResult
from modules.datagen.checks.episode import GateCtx
from modules.datagen.checks.episode import make_result
from modules.datagen.checks.episode import tool_map
from modules.datagen.checks.episode import unknown
from modules.datagen.checks.episode.provenance import _text_has
from modules.datagen.checks.episode.provenance import _year
from modules.datagen.checks.episode.provenance import speech_texts
from modules.datagen.checks.episode.textutil import contains_term
from modules.datagen.checks.episode.textutil import leaves
from modules.datagen.checks.episode.textutil import norm
from modules.datagen.checks.episode.textutil import span_f1
from modules.datagen.checks.episode.textutil import VI_MARKS


_CODE_TOKEN = re.compile(r"\b[a-z]+_\d+\b|\b[a-z_]+\.[a-z_]{3,}\b")
_JSON_LIKE = re.compile(r"[{}\[\]]|\"\s*:")


@dataclass(frozen=True)
class RequestBounds:


    min_words: int = 3
    max_words: int = 80


def _author(case: Any, ctx: GateCtx) -> dict | None:
    return ctx.blobs.get_json(case.author_sha) if case.author_sha else None


def _texts(case: Any, ctx: GateCtx) -> tuple[str, str]:

    spoken = speech_texts(case, "text", ctx).get(
        case.public.utterance.audio, case.public.utterance.audio_text
    )
    return case.public.utterance.audio_text, spoken


def history_texts(case: Any, ctx: GateCtx) -> list[str]:

    spoken = speech_texts(case, "text", ctx)
    out = []
    for t in case.public.history:
        if t.get("role") == "user":
            out += [t.get("audio_text", ""), spoken.get(t.get("audio", ""), "")]
        else:
            out.append(str(t.get("text") or ""))
    return [x for x in out if x.strip()]


def history_result_has(case: Any, value: Any) -> bool:

    for t in case.public.history:
        for _, leaf in leaves(list(t.get("tool_results") or [])):
            if (
                leaf is not None
                and not isinstance(leaf, bool)
                and (
                    norm(leaf) == norm(value)
                    or (isinstance(leaf, str) and contains_term(leaf, str(value)))
                )
            ):
                return True
    return False


def history_referenced(author: dict) -> list:

    calls = (author.get("blueprint") or {}).get("calls") or ()
    refs = [r for c in calls if isinstance(c, dict) for r in (c.get("args") or {}).values() if isinstance(r, dict)]
    return [r["literal"] for r in refs if r.get("kind") == "history" and r.get("literal") is not None]


def states_one(phrase: Any, values: list) -> bool:

    from modules.datagen.sources.synthetic.apps import _states

    return any(norm(phrase) == norm(v) or _states(str(phrase), v) for v in values)


def must_say_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    name, author = "MUST_SAY", _author(case, ctx)
    if author is None:
        return unknown(ctx, name, "no_author_notes", must_say_gate)
    values = [v for v in author.get("must_say", []) if str(v).strip()]
    if not values:
        return unknown(ctx, name, "empty_applicable_set", must_say_gate)
    _, spoken = _texts(case, ctx)
    now_year = _year(getattr(case.public, "context", None) or {})
    reasons = [f"missing:{i}" for i, v in enumerate(values) if not _text_has(v, spoken, now_year)]
    return make_result(
        ctx,
        name,
        "fail" if reasons else "pass",
        reasons,
        {"case_id": case.case_id, "must_say": values, "spoken": spoken},
        must_say_gate,
    )


GROUNDED_KINDS = ("utterance", "free_text")


GROUNDING_F1 = 0.75


_LETTER_WORD = re.compile(r"[^\W\d_]+")


def is_vietnamese(text: str) -> bool:

    ws = _LETTER_WORD.findall(norm(text))
    if not ws:
        return False
    if any(c in _VI_ONLY for w in ws for c in w):
        return True
    return sum(any(c in VI_MARKS for c in w) for w in ws) / len(ws) >= 0.5


def ungrounded_free_text(case: Any, ctx: GateCtx) -> list[dict]:

    from modules.datagen.sources.asr.base import to_spoken

    tools = tool_map(case.public.catalog)
    spoken = speech_texts(case, "text", ctx)
    texts = [t for t in spoken.values() if t] or [case.public.utterance.audio_text]
    speech_vi = is_vietnamese(" ".join(texts))
    marked = "text_lang:en" in getattr(case, "tags", ())
    authored = ((_author(case, ctx) or {}).get("blueprint") or {}).get("calls", ()) if marked else ()
    out = []
    for key, kind in case.gold.provenance.items():
        if kind not in GROUNDED_KINDS:
            continue
        slot, _, arg = key.partition(".")
        call = case.gold.calls[int(slot.removeprefix("call_"))]
        value = (call.get("arguments") or {}).get(arg)
        props = tools.get(call["name"], {}).get("parameters", {}).get("properties", {})
        if props.get(arg, {}).get("x-match") != "fuzzy" or not isinstance(value, str):
            continue
        if marked:
            index = int(slot.removeprefix("call_"))
            planned = authored[index] if index < len(authored) else {}
            ref = (planned.get("args") or {}).get(arg) or {}
            if (f"translation:{key}" in case.tags and kind == "free_text" and ref.get("kind") == "free_text" and ref.get("translated_from")
                    and planned.get("tool") == call["name"] and ref.get("literal") == value):
                continue
        elif is_vietnamese(value) != speech_vi:
            continue
        said = to_spoken(value)
        best = max(max(span_f1(value, t), span_f1(said, t)) for t in texts)
        if best <= GROUNDING_F1:
            out.append(
                {"arg": arg, "tool": call["name"], "value": value, "f1": round(best, 3)}
            )
    return out


def parse_ungrounded_message(message: str) -> dict | None:

    import ast

    m = _UNGROUNDED_MESSAGE.match(message)
    if m is None:
        return None
    try:
        value = ast.literal_eval(m["value"])
    except (ValueError, SyntaxError):
        return None
    return {"tool": m["tool"], "arg": m["arg"], "value": value, "f1": float(m["f1"])}


def _user_texts(case: Any) -> list[str]:

    texts = [case.public.utterance.audio_text] + [
        t.get("audio_text", "") for t in case.public.history if t.get("role") == "user"
    ]
    return [unicodedata.normalize("NFC", t) for t in texts if t and t.strip()]


def _phrase(value: str, flags: int = 0) -> re.Pattern:

    words = r"\s+".join(map(re.escape, value.split()))
    return re.compile(rf"(?<!\w){words}(?!\w)", flags)


def literal_case_mismatches(case: Any) -> list[dict]:

    tools = tool_map(case.public.catalog)
    texts = _user_texts(case)
    out = []
    for key, kind in (case.gold.provenance or {}).items():
        if kind not in GROUNDED_KINDS:
            continue
        slot, _, arg = key.partition(".")
        call = case.gold.calls[int(slot.removeprefix("call_"))]
        value = (call.get("arguments") or {}).get(arg)
        props = tools.get(call["name"], {}).get("parameters", {}).get("properties", {})
        if (
            not isinstance(value, str)
            or not value.strip()
            or props.get(arg, {}).get("x-match") == "fuzzy"
        ):
            continue
        value = unicodedata.normalize("NFC", value)
        if any(_phrase(value).search(t) for t in texts):
            continue
        loose = _phrase(value, re.IGNORECASE)
        said = next((m.group(0) for t in texts if (m := loose.search(t))), None)
        if said is not None:
            out.append({"arg": arg, "tool": call["name"], "value": value, "said": said})
    return out


def must_not_say_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    name, author = "MUST_NOT_SAY", _author(case, ctx)
    if author is None:
        return unknown(ctx, name, "no_author_notes", must_not_say_gate)
    values = [v for v in author.get("must_not_say", []) if str(v).strip()]
    if not values:
        return unknown(ctx, name, "empty_applicable_set", must_not_say_gate)
    written, spoken = _texts(case, ctx)
    reasons = [
        f"said:{i}"
        for i, v in enumerate(values)
        if contains_term(written, v) or contains_term(spoken, v)
    ]
    history = history_texts(case, ctx)
    taken = history_referenced(author)
    reasons += [
        f"said_history:{i}"
        for i, v in enumerate(values)
        if any(contains_term(h, v) for h in history) and not history_result_has(case, v) and not states_one(v, taken)
    ]
    return make_result(
        ctx,
        name,
        "fail" if reasons else "pass",
        reasons,
        {
            "case_id": case.case_id,
            "must_not_say": values,
            "written": written,
            "history": history,
        },
        must_not_say_gate,
    )


def req_style_gate(
    case: Any, rollout: Any, ctx: GateCtx, bounds: RequestBounds = RequestBounds()
) -> GateResult:
    name, written = "REQ_STYLE", case.public.utterance.audio_text
    if not written.strip():
        return unknown(ctx, name, "empty_request", req_style_gate)
    reasons = []
    n = len(written.split())
    if not bounds.min_words <= n <= bounds.max_words:
        reasons.append(f"length_{n}w")
    if _JSON_LIKE.search(written):
        reasons.append("json_like")
    if _CODE_TOKEN.search(written):
        reasons.append("code_token")
    if any(norm(written).startswith(o) for o in STOCK_OPENERS):
        reasons.append("stock_opener")
    return make_result(
        ctx,
        name,
        "fail" if reasons else "pass",
        reasons,
        {"case_id": case.case_id, "request": written},
        req_style_gate,
        {"min_words": bounds.min_words, "max_words": bounds.max_words},
    )
