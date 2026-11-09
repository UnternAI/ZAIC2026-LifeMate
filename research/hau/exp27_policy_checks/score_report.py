from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.scoring import behaviour, call_match, fuzzy_keys, score_sample
from lifemate.lb_score import score_sample_lb

ASK = "sys.ask_missing_info"


def _writes(calls, catalog):
    return [c for c in calls if (catalog.get(c["name"]) or {}).get("kind") == "write"]


def _pair(pred_writes, gold_writes):
    used, pairs = set(), []
    for pred in pred_writes:
        for index, gold in enumerate(gold_writes):
            if index not in used and pred.get("name") == gold.get("name"):
                used.add(index)
                pairs.append((pred, gold))
                break
    return pairs, len(gold_writes) - len(pairs)


def argument_stats(pred_calls, gold_calls, catalog) -> dict:
    pairs, unpaired = _pair(_writes(pred_calls, catalog), _writes(gold_calls, catalog))
    correct = total = dropped = optional = 0
    for pred, gold in pairs:
        fuzzy = fuzzy_keys(catalog, gold["name"])
        props = ((catalog.get(gold["name"]) or {}).get("parameters") or {}).get("properties") or {}
        required = set(((catalog.get(gold["name"]) or {}).get("parameters") or {}).get("required") or [])
        pred_args = pred.get("arguments") or {}
        for key, value in (gold.get("arguments") or {}).items():
            if key in fuzzy:
                continue
            total += 1
            if pred_args.get(key, object()) == value:
                correct += 1
            if key not in required and key in props and key not in pred_args:
                dropped += 1
                optional += 1
            elif key not in required and key in props:
                optional += 1
    for gold in _writes(gold_calls, catalog):
        if not any(gold is item for _pred, item in pairs):
            fuzzy = fuzzy_keys(catalog, gold["name"])
            props = ((catalog.get(gold["name"]) or {}).get("parameters") or {}).get("properties") or {}
            required = set(((catalog.get(gold["name"]) or {}).get("parameters") or {}).get("required") or [])
            for key in (gold.get("arguments") or {}):
                if key in fuzzy:
                    continue
                total += 1
                if key not in required and key in props:
                    optional += 1
                    dropped += 1
    matched = 0
    pred_w, gold_w = _writes(pred_calls, catalog), _writes(gold_calls, catalog)
    used = set()
    for pred in pred_w:
        for index, gold in enumerate(gold_w):
            if index not in used and call_match(pred, gold, catalog):
                used.add(index)
                matched += 1
                break
    return {"write_matched": matched, "pred_writes": len(pred_w), "gold_writes": len(gold_w),
            "arg_correct": correct, "arg_total": total, "optional_dropped": dropped, "optional_total": optional,
            "unpaired_gold_writes": unpaired}


def regressions(baseline: dict, other: dict) -> dict:
    base = {item["id"]: item for item in baseline["per_id"]}
    lower = 0
    delta_o, delta_l = [], []
    for item in other["per_id"]:
        prev = base[item["id"]]
        delta_o.append(item["official"] - prev["official"])
        delta_l.append(item["lb"] - prev["lb"])
        if item["official"] < prev["official"] - 1e-12 or item["lb"] < prev["lb"] - 1e-12:
            lower += 1
    n = len(delta_o)
    return {"n": n, "n_lower": lower,
            "mean_delta_official": 100 * sum(delta_o) / n,
            "mean_delta_lb": 100 * sum(delta_l) / n}


def public_view(report: dict) -> dict:
    shown = dict(report)
    shown.pop("per_id", None)
    return shown


if __name__ == "__main__":
    main()
