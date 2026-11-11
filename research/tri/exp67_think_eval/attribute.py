from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from common.env import load_catalog, load_samples
from common.scoring import fuzzy_keys, gold_hash, token_f1
from lifemate.lb_score import call_match_lb, score_sample_lb

ASK = "sys.ask_missing_info"


ISO = re.compile(r"^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2})")


def norm(s: str) -> str:
    return unicodedata.normalize("NFC", str(s)).lower()


def leaves(v):
    if isinstance(v, dict):
        for x in v.values():
            yield from leaves(x)
    elif isinstance(v, list):
        for x in v:
            yield from leaves(x)
    else:
        yield v


def has(th: str, v) -> bool | None:

    if isinstance(v, (dict, list)):
        ls = [x for x in leaves(v) if not isinstance(x, bool) and x not in (None, "")]
        if not ls:
            return None
        r = [has(th, x) for x in ls]
        r = [x for x in r if x is not None]
        return all(r) if r else None
    if v is None or isinstance(v, bool) or v == "":
        return None
    t = norm(th)
    if isinstance(v, (int, float)):
        s = str(int(v)) if float(v).is_integer() else str(v)
        return bool(re.search(rf"(?<![\d.]){re.escape(s)}(?![\d])", t.replace(".", "").replace(",", ""))) or s in t
    s = norm(v)
    m = ISO.match(s)
    if m:
        return m.group(1) in t and m.group(2) in t
    if len(s.split()) >= 3:
        vt = re.findall(r"\w+", s)
        tt = set(re.findall(r"\w+", t))
        return sum(w in tt for w in vt) / len(vt) >= 0.6
    return s in t


def calls_with_thinking(tr, full=False):

    out, stop_th, rounds, prev = [], None, 0, ""
    for m in tr["messages"]:
        if m["role"] != "assistant":
            continue
        th = m.get("reasoning_content") or ""
        if full:
            th, prev = prev + "\n" + th, prev + "\n" + th
        if m.get("tool_calls"):
            for c in m["tool_calls"]:
                f = c.get("function", c)
                a = f.get("arguments")
                if isinstance(a, str):
                    try:
                        a = json.loads(a)
                    except Exception:
                        a = {}
                out.append((f["name"], a or {}, th, rounds))
            rounds += 1
        else:
            stop_th = th
    return out, stop_th


if __name__ == "__main__":
    main()
