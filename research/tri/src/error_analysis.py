from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
from common.scoring import call_match, fuzzy_keys, score_sample, token_f1
from lifemate.asr import load_cache
from lifemate.data import import_tool_env, load_catalog, load_jsonl, load_split
from asr_eval import utt_metrics


def behaviour(calls) -> str:
    if not calls:
        return "empty"
    return "ask" if any(c["name"] == "sys.ask_missing_info" for c in calls) else "act"


def match(pred, gold, catalog):
    used, pairs = set(), []
    for i, pc in enumerate(pred):
        for j, gc in enumerate(gold):
            if j not in used and call_match(pc, gc, catalog):
                used.add(j)
                pairs.append((i, j))
                break
    mp = {i for i, _ in pairs}
    return [p for i, p in enumerate(pred) if i not in mp], [g for j, g in enumerate(gold) if j not in used]


if __name__ == "__main__":
    main()
