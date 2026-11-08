from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import gs_common
import common.scoring as cscoring
from common.scoring import behaviour

import gates_audit


def replay_capture(rows: list[dict], flags: str, modules: str):
    captured: dict = {}
    orig = cscoring.evaluate
    cscoring.evaluate = lambda split, p, ids_: (captured.update(p), orig(split, p, ids_))[1]
    try:
        res = gates_audit.dev_replay(flags.split(), rows, modules)
    finally:
        cscoring.evaluate = orig
    return res, captured


def turn_capture(rows: list[dict], gate_name: str):

    captured: dict = {}
    orig = cscoring.evaluate
    cscoring.evaluate = lambda split, p, ids_: (captured.update(p), orig(split, p, ids_))[1]
    try:
        res = gates_audit.dev_replay_turn(gate_name, rows)
    finally:
        cscoring.evaluate = orig
    return res, captured


def post_rows(rows: list[dict], score: dict, captured: dict) -> list[dict]:
    out = []
    for r in rows:
        calls = [{"name": c["name"], "arguments": c.get("arguments") or {}} for c in captured[r["id"]]["tool_calls"]]
        out.append({**{k: r[k] for k in ("id", "behaviour", "gold", "text") if k in r}, "pred": calls,
                    "score": score[r["id"]], "orig_score": r["score"], "orig_pred": r["pred"]})
    return out


def categorise(rows: list[dict], classify) -> dict:
    n = len(rows)
    lost: dict = defaultdict(float)
    cnt: dict = defaultdict(int)
    for r in rows:
        if r["score"] >= 1 - 1e-9:
            continue
        c, _ = classify(r)
        lost[c] += 1 - r["score"]
        cnt[c] += 1
    return {c: {"samples": cnt[c], "points": round(100 * v / n, 3)} for c, v in lost.items()}


if __name__ == "__main__":
    main()
