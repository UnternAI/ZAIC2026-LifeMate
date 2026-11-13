from __future__ import annotations

import json
import re
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Mapping

from modules.datagen.contracts.native import GateResult
from modules.datagen.checks.episode import ASK
from modules.datagen.checks.episode import GateCtx
from modules.datagen.checks.episode import kind_of
from modules.datagen.checks.episode import make_result
from modules.datagen.checks.episode import tool_map
from modules.datagen.checks.episode import unknown
import modules.datagen.checks.episode.calc as calcmod
from modules.datagen.checks.episode.textutil import contains_term
from modules.datagen.checks.episode.textutil import dates_in_text
from modules.datagen.checks.episode.textutil import has_number
from modules.datagen.checks.episode.textutil import leaves
from modules.datagen.checks.episode.textutil import names_option
from modules.datagen.checks.episode.textutil import norm
from modules.datagen.checks.episode.textutil import same_number
from modules.datagen.checks.episode.textutil import reference_year
from modules.datagen.checks.episode.textutil import spoken_value_in
from modules.datagen.checks.episode.textutil import span_f1
from modules.datagen.checks.episode.textutil import times_in_text

NAME = "PROVENANCE"
_ISO = re.compile(
    r"(\d{4}-\d{2}-\d{2})(?:T(\d{2}:\d{2})(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?"
)
_TIME_ONLY = re.compile(r"(\d{1,2}:\d{2})(?::\d{2})?")
_NUMERIC_STR = re.compile(r"-?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class VisibleView:


    utterance: str = ""
    history: str = ""
    results: tuple[
        tuple[str, Any], ...
    ] = ()
    context: Mapping[str, Any] = field(default_factory=dict)
    calcs: Mapping[str, str] = field(
        default_factory=dict
    )


def speech_texts(case: Any, track: str, ctx: GateCtx) -> dict[str, str]:
    return ctx.speech(case, track) if ctx.speech else case.public.texts(track)


def visible_view(case: Any, rollout: Any, upto: int, ctx: GateCtx) -> VisibleView:

    texts = speech_texts(case, rollout.track, ctx)
    final = texts.get(case.public.utterance.audio, case.public.utterance.audio_text)
    hist = [v for k, v in texts.items() if k != case.public.utterance.audio]
    hist += [
        str(h.get("text", ""))
        for h in case.public.history
        if h.get("role") == "assistant"
    ]
    results: list[tuple[str, Any]] = []
    for i, h in enumerate(case.public.history):
        for j, r in enumerate(h.get("tool_results") or []):
            results.append((f"h{i}.{j}", r))
    for t in rollout.turns[:upto]:
        if t.result is not None:
            results.append((f"r{t.round}", t.result))
    now = case.public.context.get("current_time")
    notes = [(t.round, t.note or "") for t in rollout.turns[: upto + 1]]
    calcs = calcmod.verified_results(
        notes, ctx.calc or calcmod.default_api(), now, is_spoken=calcmod.spoken(ctx)
    )
    return VisibleView(
        final, "\n".join(hist), tuple(results), case.public.context, calcs
    )


def _year(context: Mapping[str, Any]) -> int | None:

    return reference_year(context.get("current_time"))


def _text_has(value: Any, text: str, now_year: int | None = None) -> bool:

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if has_number(float(value), text):
            return True
    elif _NUMERIC_STR.fullmatch(str(value)) and has_number(float(str(value)), text):
        return True
    return spoken_value_in(value, text, now_year=now_year)


def _result_match(value: Any, visible: VisibleView) -> str | None:
    for rnd, res in visible.results:
        for path, leaf in leaves(res):
            if isinstance(leaf, bool) or leaf is None:
                continue
            if isinstance(value, (int, float)) and isinstance(leaf, (int, float)):
                if same_number(float(value), float(leaf)):
                    return f"{rnd}.{path}"
            elif norm(leaf) == norm(value):
                return f"{rnd}.{path}"
    return None


def classify_value(
    arg_path: str, value: Any, schema: dict, visible: VisibleView
) -> tuple[str, str] | None:

    if isinstance(value, bool):
        return "bool", "bool"
    key = calcmod.canonical(value)
    if key in visible.calcs:
        return "calc", f"calc:{visible.calcs[key]}"
    if (loc := _result_match(value, visible)) is not None:
        return "result", loc
    if (
        isinstance(value, str)
        and (dt := _classify_datetime(value, visible)) is not None
    ):
        return dt
    if _text_has(value, visible.utterance, _year(visible.context)):
        return "utterance", str(value)
    if _text_has(value, visible.history, _year(visible.context)):
        return "history", str(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value < 0:


        if _text_has(-value, visible.utterance, _year(visible.context)):
            return "utterance", str(value)
        if _text_has(-value, visible.history, _year(visible.context)):
            return "history", str(value)
    for path, leaf in leaves(visible.context):
        if (
            leaf is not None
            and not isinstance(leaf, bool)
            and norm(leaf) == norm(value)
        ):
            return "context", path
    enum = schema.get("enum") or (schema.get("items") or {}).get("enum")
    if enum and value in enum:
        return "enum", str(value)
    return None


def quota_class(kind: str | None, value: Any) -> str | None:

    if kind == "result":
        return "result"
    if kind == "calc":
        return "datetime" if isinstance(value, str) and _ISO.match(value) else "number"
    if kind in ("utterance", "history"):
        return "verbatim"
    return "free_enum" if kind else None


def _leaf_field(locator: str) -> str | None:

    m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)$", locator.split(".", 1)[-1])
    return m.group(1) if m else None


def _cited(
    value: Any, kind: str, locator: str, note: str, now_year: int | None = None
) -> bool:
    if kind == "bool":
        return True
    if kind == "calc":
        expr = locator.removeprefix("calc:")
        if norm(expr) in norm(note) or contains_term(note, calcmod.canonical(value)):
            return True


        return not (isinstance(value, str) and _ISO.fullmatch(value)) and _text_has(value, note, now_year)
    if isinstance(value, str) and (m := _ISO.fullmatch(value)):
        t = m.group(2)
        return value in note or (
            m.group(1) in note and (t is None or t in note or t in times_in_text(note))
        )
    if _text_has(value, note, now_year):
        return True
    if kind == "enum" and isinstance(value, str) and names_option(note, value):
        return True
    if kind == "result":
        leaf = _leaf_field(locator)
        return (
            isinstance(value, (int, float))
            and leaf is not None
            and len(leaf) > 2
            and (
                contains_term(note, leaf) or contains_term(note, leaf.replace("_", " "))
            )
        )
    return contains_term(note, locator)


def _is_write(tools: Mapping[str, dict], call: dict | None) -> bool:
    return (
        bool(call)
        and call.get("name") != ASK
        and kind_of(tools, call["name"]) == "write"
    )


def fuzzy_supported(
    value: Any, schema: dict, visible: VisibleView, f1_min: float
) -> bool:

    if classify_value("", value, schema, visible) is not None:
        return True
    texts = [visible.utterance, visible.history]
    texts += [
        " ".join(str(x) for _, x in leaves(res) if isinstance(x, str))
        for _, res in visible.results
    ]
    return any(span_f1(value, t) > f1_min for t in texts if t)


def classified_values(case: Any, rollout: Any, ctx: GateCtx) -> list[ValueClass]:

    tools = tool_map(case.public.catalog)
    out: list[ValueClass] = []
    for i, t in enumerate(rollout.turns):
        if (
            t.round < rollout.prefix_rounds
            or not _is_write(tools, t.call)
            or (t.result or {}).get("ok") is False
        ):
            continue
        view = visible_view(case, rollout, i, ctx)
        props = (tools[t.call["name"]].get("parameters") or {}).get("properties") or {}
        for arg, val in (t.call.get("arguments") or {}).items():
            spec = props.get(arg) or {}
            for path, leaf in leaves(val, arg):
                if leaf is None or leaf == "":
                    continue
                if spec.get("x-match") == "fuzzy":
                    ok = fuzzy_supported(leaf, spec, view, ctx.cfg.fuzzy_f1_min)
                    out.append(
                        ValueClass(
                            t.round,
                            path,
                            "fuzzy" if ok else None,
                            None,
                            "free_enum" if ok else None,
                            True,
                        )
                    )
                    continue
                c = classify_value(path, leaf, spec, view)
                kind, loc = c if c else (None, None)
                out.append(
                    ValueClass(
                        t.round,
                        path,
                        kind,
                        loc,
                        quota_class(kind, leaf),
                        kind is not None and _cited(
                            leaf, kind, loc, t.note or "", _year(view.context)
                        ),
                    )
                )
    return out
