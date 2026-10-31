from __future__ import annotations

import argparse
import difflib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from harness6 import Ext, GatedEnvironment6, L
from common.env import load_catalog, load_samples, new_env
from feedback import ASK, Feedback, fold, model_name
from tau2.data_model.message import ToolCall


def noisy(text: str, seed: str, drop: float = 0.3) -> str:

    rnd = random.Random(seed)
    return " ".join(w for w in text.split() if rnd.random() >= drop)


def generic_id(ref: str, seen: set) -> str | None:
    coll = ref.partition(".")[2] or ref
    stem = coll[:-1] if coll.endswith("s") and len(coll) > 3 else coll
    return next((c for c in (f"{stem}_1", f"{stem}_01", f"{stem}_x1") if c not in seen), None)


def contains(msg: str, v) -> bool:
    if isinstance(v, str):
        return v in msg
    return json.dumps(v, ensure_ascii=False) in msg


def mutate_id(v: str, seen: set) -> str | None:
    for k in (57, 91, 313):
        m = re.search(r"(\d+)$", v)
        w = re.sub(r"(\d+)$", lambda g: str(int(g.group(1)) + k).zfill(len(g.group(1))), v) if m else f"{v}_{k}"
        if w not in seen:
            return w
    return None


def alt_format(v: str, fmt: str) -> str | None:
    if fmt == "date" and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        y, m, d = v.split("-")
        return f"{d}/{m}/{y}"
    if fmt == "date-time" and len(v) >= 16 and v[10] == "T":
        return v[:10] + " " + v[11:16]
    if fmt == "time" and re.fullmatch(r"\d{1,2}:\d{2}", v):
        h, m = v.split(":")
        return f"{int(h)}h{m}"
    return None


def swap_tokens(name: str) -> str:
    app, _, t = L.real_name(name).partition(".")
    parts = t.split("_")
    t2 = "_".join(parts[:-2] + [parts[-1], parts[-2]]) if len(parts) >= 2 else t + "_now"
    return model_name(f"{app}.{t2}")


class Bench:
    def __init__(self, catalog_all: dict):
        self.catalog_all = catalog_all
        self.all_params = sorted({p for t in catalog_all.values() for p in (t.get("parameters") or {}).get(
            "properties", {})})
        self.rows = defaultdict(Counter)
        self.chars = defaultdict(list)
        self.why = defaultdict(Counter)
        self.examples = defaultdict(list)
        self.misses = defaultdict(list)


def fb_ids(genv, tool, p):
    return Feedback(genv.catalog).seen_ids(tool.props[p]["x-ref"], p, genv)


if __name__ == "__main__":
    main()
