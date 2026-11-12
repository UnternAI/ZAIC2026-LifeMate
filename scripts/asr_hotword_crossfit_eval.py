from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GRID = [("none", None, 2.5), ("legacy", 20, 2.5)] + [
    ("uts", k, s) for k in (3, 5, 10, 20) for s in (1.5, 2.5)]


def arm_name(arm):
    kind, k, s = arm
    return kind if kind in ("none", "legacy") else f"uts_k{k}_s{s}"


def edits(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def contains(norm, text, phrase):
    t, p = norm(text), norm(phrase)
    return bool(p) and any(t[i:i + len(p)] == p for i in range(len(t) - len(p) + 1))


def safe_input(path):
    path = Path(path).resolve()
    if any(part.lower().endswith("_environment") for part in path.parts):
        raise ValueError("Environment paths are forbidden")
    return path


def legacy_key_hit(item, entity_keys):
    def walk(o):
        if isinstance(o, dict):
            return any((k in entity_keys and isinstance(v, str)) or walk(v) for k, v in o.items())
        return isinstance(o, list) and any(walk(v) for v in o)
    return any(walk(h.get("tool_results")) for h in item.get("history", []) if h.get("role") == "assistant")


if __name__ == "__main__":
    main()
