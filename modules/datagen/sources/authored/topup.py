from __future__ import annotations

import dataclasses
import re
from collections import Counter
from collections.abc import Iterable
from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import Any

from modules.datagen.checks.episode.textutil import norm
from modules.datagen.sources.authored import lints
from modules.datagen.sources.authored import tables
from modules.datagen.sources.authored.pack import AuthoredPack
from modules.datagen.sources.authored.pack import PackIssue
from modules.datagen.sources.authored.pack import is_topup_key
from modules.datagen.world.appspec import TEMPORAL_FORMATS

if TYPE_CHECKING:
    from modules.datagen.sources.authored.check import CheckState
    from modules.datagen.sources.authored.tables import SlotPlan

ASK_WORDS = (22, 19)


WRITE_ARGS = (2, 3)

OPTIONAL_KINDS = ("utterance", "enum")


VOICE_ABSOLUTE = ("year_said_pct", "written_punct_pct")
SAME_ENDING_MAX = 0.5


def write_args_band(tool: Any) -> tuple[int, int, int]:

    required = sum(bool(p.required) for p in tool.params)
    return WRITE_ARGS[0], max(WRITE_ARGS[1], required), required


def _session(state: CheckState, key: str) -> dict | None:

    res = state.slots.get(key)
    sessions = (getattr(res, "report", None) or {}).get("sessions") or []
    return sessions[0] if sessions else None


def _asked(state: CheckState, key: str | None) -> tuple[str, str] | None:
    s = _session(state, key) if key else None
    return (s["ask"]["tool"], s["ask"]["param"]) if s and s.get("ask") else None


def _results(session: dict | None) -> tuple[list, list] | None:

    if session is None:
        return None
    history = [c.get("result") for turn in session.get("history", ()) for c in turn.get("calls", ())]
    return history, [c.get("result") for c in session.get("calls", ())]


def _holds(value: Any, things: Iterable[Any]) -> bool:
    from modules.datagen.sources.synthetic.apps import _in_results

    return _in_results(value, list(things))


def _states(text: str, value: Any) -> bool:
    from modules.datagen.sources.synthetic.apps import _states as states

    return states(text, value)


def _field_names(obj: Any) -> set[str]:

    if isinstance(obj, dict):
        return {k for k, v in obj.items() if v is not None} | {n for v in obj.values() for n in _field_names(v)}
    if isinstance(obj, (list, tuple)):
        return {n for v in obj for n in _field_names(v)}
    return set()


def _paths(obj: Any, prefix: str = "") -> list[tuple[str, Any]]:
    if isinstance(obj, dict):
        return [x for k, v in obj.items() for x in _paths(v, f"{prefix}.{k}" if prefix else str(k))]
    if isinstance(obj, (list, tuple)):
        return [x for n, v in enumerate(obj) for x in _paths(v, f"{prefix}.{n}" if prefix else str(n))]
    return [] if obj is None or isinstance(obj, bool) else [(prefix, obj)]


def _same_kind(leaf: Any, param: Any) -> bool:

    if param.format in TEMPORAL_FORMATS:
        return isinstance(leaf, str) and bool(lints._kind_values([leaf], param))
    if param.type in ("integer", "number"):
        return isinstance(leaf, (int, float))
    if param.enum:
        return leaf in param.enum
    return False


def exchanges(history_texts: Sequence[str]) -> list[str]:

    texts = [norm(t) for t in history_texts]
    return [" | ".join(texts[i : i + 2]) for i in range(0, len(texts), 2)]


def _note(state: CheckState, key: str, text: str, **facts: Any) -> None:

    state.notes.append(f"top-up {key}: {text}")
    res = state.slots.get(key)
    if res is not None and facts:
        res.report.setdefault("topup", {}).update(facts)


def pack_voice(pack: AuthoredPack) -> dict:

    requests: list[str] = []
    with_history = history_calls = 0
    every = {k: {x for r in sc.requests.values() for x in exchanges(r.history_texts)} for k, sc in pack.scenarios.items()}
    duplicates = []
    slots = sorted(k for k in pack.scenarios if is_topup_key(k))
    for key in slots:
        sc, doc = pack.scenarios[key], pack.flows.get(key)
        requests += [v.audio_text for r in sc.requests.values() for v in r.variants]
        turns = doc.blueprint.history if doc is not None else ()
        if turns:
            with_history += 1
            history_calls += any(t.tool_calls for t in turns)
        duplicates += [f"{key} = {other}" for other, theirs in sorted(every.items()) if other != key and every[key] & theirs]
    return {"slots": slots, "requests": requests, "with_history": with_history, "history_calls": history_calls, "duplicates": duplicates}


def voice_breaches(profile: dict, duplicates: Sequence[str], *, pooled: bool) -> list[str]:

    if not profile.get("requests"):
        return []
    out = [f"earlier-turn exchange reused: {d}" for d in duplicates]
    for name, (side, limit) in VOICE_POOLED.items():
        got = profile.get(name)
        if got is None or (not pooled and name not in VOICE_ABSOLUTE):
            continue
        if (side == "max" and got > limit) or (side == "min" and got < limit):
            out.append(f"{name} {got:g} ({'at most' if side == 'max' else 'at least'} {limit:g})")
    if not pooled and profile["top_ending_pct"] > 100 * SAME_ENDING_MAX:
        out.append(f"{profile['top_ending_pct']:g} % of the requests end on {profile['top_ending']!r} (at most half)")
    return out
