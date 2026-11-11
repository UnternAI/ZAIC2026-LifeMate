from __future__ import annotations

import collections

from common.scoring import call_match

from modules.datagen.contracts.episodes.work import Rollout

ASK = "sys.ask_missing_info"


def scored(calls, cat):
    return [
        c
        for c in calls
        if c["name"] == ASK or (cat.get(c["name"]) or {}).get("kind") == "write"
    ]


def behaviour(calls, cat):
    s = scored(calls, cat)
    if not calls:
        return "empty"
    if any(c["name"] == ASK for c in s):
        return "ask"
    return "act" if s else "read_only"


def policy_class(pred, gold, ok, cat):
    bg, bp = behaviour(gold, cat), behaviour(pred, cat)
    if ok:
        return "ok"
    if bg == "empty":
        return "acted_on_empty"
    if bp in ("empty",):
        return "empty_instead"
    gw = collections.Counter(c["name"] for c in scored(gold, cat) if c["name"] != ASK)
    pw = collections.Counter(c["name"] for c in scored(pred, cat) if c["name"] != ASK)
    if bg == "ask":
        if bp == "ask":
            return "ask_wrong"
        return "act_instead_of_ask"
    if bp == "ask" and not pw:
        return "ask_instead_of_act"
    if bp == "read_only":
        return "missing_write"
    miss, extra = gw - pw, pw - gw
    if miss and extra:
        return "wrong_tool"
    if miss:
        return "missing_write"
    if extra:
        return "extra_write"
    return "value_error"


def breakpoint(env_calls, gold, cat, last_round):
    left = list(scored(gold, cat))
    for k, c in enumerate(env_calls):
        if c["name"] != ASK and (cat.get(c["name"]) or {}).get("kind") != "write":
            continue
        j = next((j for j, g in enumerate(left) if call_match(c, g, cat)), None)
        if j is None:
            return {
                "type": "wrong_action",
                "round": c["round"],
                "call_index": k,
                "call": c,
                "gold_left": left,
            }
        left.pop(j)
    if left:
        return {
            "type": "early_stop",
            "round": last_round,
            "call_index": len(env_calls),
            "call": None,
            "gold_left": left,
        }
    return {
        "type": "hash_only",
        "round": last_round,
        "call_index": len(env_calls),
        "call": None,
        "gold_left": [],
    }


def round_calls(rollout: Rollout) -> list[dict]:

    return [
        {**t.call, "round": t.round}
        for t in rollout.turns
        if t.call is not None and t.result is not None
    ]
