from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_numbers import CACHE
from teacher_think_check import CALL, PARAM


def walk(props, pre=()):
    for k, p in (props or {}).items():
        if p.get("type") == "array" and isinstance(p.get("items"), dict) and p["items"].get("properties"):
            yield from walk(p["items"]["properties"], pre + (k,))
        else:
            yield pre + (k,), p


def get(args, path):

    if len(path) == 1:
        v = (args or {}).get(path[0])
        return [] if v is None else [v]
    v = (args or {}).get(path[0])
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            return []
    if not isinstance(v, list):
        return []
    return [x.get(path[1]) for x in v if isinstance(x, dict) and x.get(path[1]) is not None]


DT = re.compile(r"(\d{4}-\d{2}-\d{2})(?:T(\d{2}:\d{2})(?::\d{2})?)?")


def fmt(c):
    n = c.get("n", 0)
    return f"n={n}: " + "; ".join(f"{k} {x} ({100 * x / max(1, n):.0f}%)" for k, x in sorted(c.items(), key=lambda kv: -kv[1]) if k != "n")


if __name__ == "__main__":
    main()
