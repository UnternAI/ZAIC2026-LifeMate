from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Literal

from modules.datagen.sources.base import ASK, Rejection
from modules.datagen.sources.curriculum.splits import read_id_list

Side = Literal["all", "write_side", "read_side"]
PROTECTED_IDS = "configs/holdout_0.txt"


def protected_ids() -> frozenset[str]:

    return frozenset(read_id_list(PROTECTED_IDS))


@dataclass(frozen=True)
class Selection:
    app: str
    shape: str
    last_write: str


def select_app(sample: dict, catalog: dict, side: Side) -> Selection | Rejection:

    if side not in ("write_side", "read_side"):
        raise ValueError("single-app selection requires write_side or read_side")
    specs = {
        t["name"]: (a["id"], t["kind"]) for a in catalog["apps"] for t in a["tools"]
    }
    calls = sample["label"]["tool_calls"]
    resolved = []
    for i, call in enumerate(calls):
        if call["name"] == ASK:
            continue
        spec = specs.get(call["name"])
        if spec is None or spec[1] not in ("read", "write"):
            return Rejection(("c3:unknown_gold_tool_kind",))
        if spec[0] != "sys":
            resolved.append((i, call["name"], *spec))
    if len({app for _, _, app, _ in resolved}) < 2:
        return Rejection(("c3:gold_reaches_fewer_than_two_apps",))
    writes = [c for c in resolved if c[3] == "write"]
    if not writes:
        return Rejection(("c3:no_gold_write",))
    last = writes[-1]
    if side == "write_side":
        if not any(i < last[0] and app != last[2] for i, _, app, _ in resolved):
            return Rejection(("c3:no_other_app_before_last_write",))
        chosen = last[2]
    else:
        first = resolved[0]
        if first[0] != 0 or first[3] != "read":
            return Rejection(("c3:first_gold_call_is_not_read",))
        if first[2] == last[2]:
            return Rejection(("c3:first_read_app_equals_last_write_app",))
        chosen = first[2]
    order: dict[str, int] = {}
    shape = []
    for _, _, app, kind in resolved:
        order.setdefault(app, len(order) + 1)
        shape.append(f"{'R' if kind == 'read' else 'W'}{order[app]}")
    return Selection(chosen, " ".join(shape), last[1])
