from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from analyze_think_gain import f1
from lifemate.temporal_ir import now_from_prompt, resolve_ctx


ISO = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["time_ir", "freetext"])
    ap.add_argument("--packet", type=Path, required=True)
    ap.add_argument("--thinking", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    (cmd_time if a.kind == "time_ir" else cmd_free)(a)


if __name__ == "__main__":
    main()
