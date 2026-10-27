from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_eval import CAT_KEYS, HONORIFIC, VI_SYLLABLE, _turns, context_tokens, lenient, name_tokens, utt_metrics
from common.env import load_catalog
from common.scoring import evaluate as score_eval, fuzzy_keys
from lifemate.asr_post import post
from lifemate.data import load_split
from lifemate.textnorm import norm


ID_LIKE = re.compile(r"^[a-z]+[_-]\d+|@|^https?:|^\+?\d[\d\s.-]{6,}$")


def foreign(t: str) -> bool:
    return t.isascii() and t.isalpha() and len(t) >= 2 and not VI_SYLLABLE.fullmatch(t)


def arg_tokens(x, catalog):

    out = defaultdict(list)
    for c in x["label"]["tool_calls"]:
        if c["name"].startswith("sys."):
            continue
        fz = fuzzy_keys(catalog, c["name"])
        for k, v in (c.get("arguments") or {}).items():
            vals = v if isinstance(v, list) else [v]
            for val in vals:
                if isinstance(val, bool) or not isinstance(val, (str, int, float)) or ID_LIKE.search(str(val)):
                    continue
                for t in set(norm(str(val))):
                    if t not in HONORIFIC:
                        out[t].append((f"{c['name']}.{k}", "fuzzy" if k in fz else "exact"))
    return out


def deletion_runs(ops, k=3):
    runs, cur = [], []
    for op, a, _ in ops:
        if op == "D":
            cur.append(a)
        else:
            if len(cur) >= k:
                runs.append(" ".join(cur))
            cur = []
    if len(cur) >= k:
        runs.append(" ".join(cur))
    return runs


if __name__ == "__main__":
    main()
