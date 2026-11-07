from __future__ import annotations

import argparse
import ast
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lifemate.spoken import to_spoken
from queg_eval import eqnum, in_utter, non_num, num_params, unit_off, values


TRI = Path(__file__).resolve().parents[1]


def words(s):

    return [VARIANT.get(w, w) for w in re.findall(r"\w+", (s or "").lower())]


def norm_text(s):
    return " ".join(words(s))


def main_line(q):
    m = re.search(r"^main:\s*(.*)$", q or "", re.M)
    return m.group(1) if m else (q or "")


def gold_values(gold, tools):

    out = []
    for i, g in gold.items():
        gw = [c for c in g if (tools.get(c["name"]) or {}).get("kind") == "write"]
        for c in gw:
            paths = num_params(tools.get(c["name"]) or {})
            for path in paths:
                for j, v in enumerate(values(c.get("arguments"), path)):
                    out.append((i, c, paths, path, j, v, gw))
    return out


def said(text, v):
    if in_utter(text, v):
        return True
    forms = {to_spoken(str(v))}
    try:
        forms.add(to_spoken(str(int(float(v)))))
    except (TypeError, ValueError):
        pass
    t = f" {norm_text(text)} "
    return any(f" {norm_text(x)} " in t for x in forms if norm_text(x))


def fmt(C):
    n = C.pop("n", 0)
    s = f"n={n}: " + "; ".join(f"{k} {x} ({100 * x / max(1, n):.0f}%)" for k, x in sorted(C.items(), key=lambda kv: -kv[1]))
    C["n"] = n
    return s


if __name__ == "__main__":
    main()
