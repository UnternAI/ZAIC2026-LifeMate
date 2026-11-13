from __future__ import annotations

import re
from typing import Any
from typing import Sequence

from modules.datagen.checks.episode import GateCtx, make_result, tool_map, unknown
from modules.datagen.checks.episode import episode
from modules.datagen.checks.episode.textutil import (
    contains_term,
    leaves,
    reference_year,
)
from modules.datagen.contracts.native import GateResult, canonical_hash

NAME = "ASR_READ_RECOVERY"
TAG = "asr:read_recovery"
VERSION = "own_gold_reads.v1"


def applicable(case: Any, rollout: Any, ctx: GateCtx) -> bool:
    return TAG in getattr(case, "tags", ()) and getattr(rollout, "track", None) == "asr"


def _equal(value: Any, wanted: str) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (str, int, float))
        and str(value) == wanted
    )


def _mentions(call: dict, value: str) -> bool:
    return any(
        _equal(leaf, value) or isinstance(leaf, str) and contains_term(leaf, value)
        for _, leaf in leaves(call.get("arguments") or {})
    )


def _lost(case: Any, values: Sequence[str]) -> list[str]:
    from modules.datagen.sources.asr.base import survives
    from modules.datagen.sources.base import render_of

    if case.public.utterance.block is None:
        return []
    render = render_of(case.public)
    year = reference_year(case.public.context.get("current_time"))
    return [
        str(v)
        for v in dict.fromkeys(values)
        if survives(v, render, now_year=year) is None
    ]


def _unique(reads: list[dict], value: str, key: str) -> dict | None:

    matches, candidates = [], []
    for read in reads:
        for path, leaf in leaves(read["result"]):
            field = re.sub(r"\[\d+\]", "", path).rsplit(".", 1)[-1]
            if field == key and leaf is not None and not isinstance(leaf, bool):
                candidates.append((read, path, leaf))
            if _equal(leaf, value):
                matches.append((read, path, leaf))
    if len(matches) != 1 or len(candidates) != 1 or matches[0] != candidates[0]:
        return None
    read, path, _ = matches[0]
    return {
        "value": value,
        "argument": key,
        "read_index": read["index"],
        "path": path,
        "call": read["call"],
        "result_hash": canonical_hash(read["result"]),
    }


def _targets(
    calls: Sequence[dict], tools: dict, lost: list[str]
) -> dict[str, str] | None:
    targets = {}
    for value in lost:
        uses = [c for c in calls if _mentions(c, value)]
        if not uses or tools.get(uses[0]["name"], {}).get("kind") != "write":
            return None
        keys = {
            re.sub(r"\[\d+\]", "", p).rsplit(".", 1)[-1]
            for c in uses
            if tools.get(c["name"], {}).get("kind") == "write"
            for p, v in leaves(c.get("arguments") or {})
            if _equal(v, value)
        }
        if len(keys) != 1:
            return None
        targets[value] = next(iter(keys))
    return targets


def recovery_candidates(
    case: Any, values: Sequence[str], blobs: Any
) -> tuple[list[str], list[dict]]:

    from modules.datagen.sources.base import stated_values

    lost = _lost(case, values)
    if (
        not lost
        or TAG not in case.tags
        or not case.author_sha
        or case.env.kind != "synth"
        or case.gold.behaviour != "act"
    ):
        return lost, []
    data = blobs.get_json(case.author_sha).get("asr_recovery") or {}
    if (
        data.get("version") != VERSION
        or data.get("gold_calls_hash") != canonical_hash(case.gold.calls)
        or data.get("gold_final_hash") != case.gold.final_hash
    ):
        return lost, []
    stated = stated_values(case.public.utterance.audio_text, case.gold.calls)
    if any(v not in stated for v in lost):
        return lost, []
    tools = tool_map(case.public.catalog)
    targets = _targets(case.gold.calls, tools, lost)
    if targets is None:
        return lost, []
    first_write = next(
        (
            i
            for i, c in enumerate(case.gold.calls)
            if tools.get(c["name"], {}).get("kind") == "write"
        ),
        0,
    )
    reads, seen = [], set()
    for read in data.get("reads", ()):
        i = read.get("index")
        if (
            type(i) is not int
            or i in seen
            or not 0 <= i < len(case.gold.calls)
            or read.get("call") != case.gold.calls[i]
            or tools.get(read["call"]["name"], {}).get("kind") != "read"
        ):
            return lost, []
        seen.add(i)
        if i >= first_write:
            continue
        result = read.get("result")
        if (
            not isinstance(result, dict)
            or result.get("ok") is False
            or any(_mentions(read["call"], v) for v in lost)
        ):
            return lost, []
        reads.append(read)

    expected = {
        i
        for i, c in enumerate(case.gold.calls[:first_write])
        if tools.get(c["name"], {}).get("kind") == "read"
    }
    if {r["index"] for r in reads} != expected:
        return lost, []
    proofs = [_unique(reads, v, targets[v]) for v in lost]
    return lost, [p for p in proofs if p is not None] if all(proofs) else []


def conditional_survival(
    case: Any, values: Sequence[str], blobs: Any
) -> GateResult | None:
    lost, candidates = recovery_candidates(case, values, blobs)
    if not candidates:
        return None
    return make_result(
        GateCtx(None, blobs),
        "ASR_SURVIVAL",
        "pass",
        ["unique_gold_read_requires_blind_proof"],
        {
            "case_hash": case.case_hash(),
            "author_sha": case.author_sha,
            "lost": lost,
            "candidates": candidates,
            "required_gate": NAME,
            "block": case.public.utterance.block,
        },
        recovery_candidates,
        {"version": VERSION, "acceptance_requires": NAME},
    )
