from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
from common.scoring import call_match, score_sample
from lifemate.data import import_tool_env, load_catalog, load_jsonl, load_split


def f1_no_hash(pred_calls, gold_calls, catalog) -> float:

    if not gold_calls:
        return float(not pred_calls)
    used, m = set(), 0
    for pc in pred_calls:
        for j, gc in enumerate(gold_calls):
            if j not in used and call_match(pc, gc, catalog):
                used.add(j)
                m += 1
                break
    if m == 0:
        return 0.0
    p, r = m / len(pred_calls), m / len(gold_calls)
    return 2 * p * r / (p + r)


def behaviour(calls) -> str:
    if not calls:
        return "empty"
    return "ask" if any(c["name"] == "sys.ask_missing_info" for c in calls) else "act"
