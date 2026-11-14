from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path


def jl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def diag(path, origin, runner_action=False):
    out = collections.defaultdict(list)
    for r in jl(path):
        if r.get("error"):
            continue
        now = set(r["now"])
        if runner_action:
            now = {x for x in now if not x.startswith("selection:")} | {x for x in r["rec"] if x.startswith("selection:")}
        out[r["key"]].append((int(r["attempt"]), sorted(now), origin))
    return out


def first(xs, ok):
    for a, rs, o in sorted(xs, key=lambda x: x[0]):
        if ok(rs):
            return o, a
    return None


if __name__ == "__main__":
    sys.exit(main())
