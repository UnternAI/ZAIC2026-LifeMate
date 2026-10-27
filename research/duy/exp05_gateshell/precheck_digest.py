from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

import gs_common
from gs_common import OUTPUTS, holdout0_ids

from common.env import load_catalog, load_samples

import digest as D
from lifemate import ASK, catalog_tools


def behaviour(sample, catalog) -> str:
    calls = sample["label"]["tool_calls"]
    if not calls:
        return "empty"
    ask = [c for c in calls if c["name"] == ASK]
    if ask:
        a = ask[0].get("arguments") or {}
        props = ((catalog.get(a.get("tool_name", ""), {}).get("parameters") or {}).get("properties")) or {}
        return "ask_ref" if any(props.get(p, {}).get("x-ref") for p in a.get("params") or []) else "ask_other"
    return "act_write" if any(catalog.get(c["name"], {}).get("kind") == "write" for c in calls) else "act_read"


def plan_rule(items: list) -> list:

    if len(items) < 2 or not all(D._has_id(x) for x in items):
        return []
    cols: list[str] = []
    for x in items:
        cols += [k for k in x if k not in cols]
    out = []
    for f in cols:
        vals = [x.get(f) for x in items]
        if D._id_like(f) or not all(isinstance(v, str) and v.strip() for v in vals):
            continue
        if any(D.DATE_LIKE.match(v) or D.NUMBER_LIKE.match(v) for v in vals):
            continue
        norm = [D._norm(v) for v in vals]
        if len(set(norm)) / len(items) < D.MIN_DISTINCT:
            continue
        out += [(f, v, n) for v, n in Counter(norm).items() if n >= 2]
    return out


def fired(result, app, refs, rule: str, dup: bool = True) -> bool:
    if not isinstance(result, dict):
        return False
    if rule == "plan":
        return any(plan_rule(v) for v in result.values() if isinstance(v, list))
    return bool(D.facts(result, app, refs if rule == "shipped" else None, dup=dup).dups)


def pairs(sample, where: str):
    if where in ("fresh", "both"):
        yield from zip(sample["label"]["tool_calls"], sample["label"].get("tool_results") or [])
    if where in ("history", "both"):
        for t in sample.get("history") or []:
            yield from zip(t.get("tool_calls") or [], t.get("tool_results") or [])


if __name__ == "__main__":
    main()
