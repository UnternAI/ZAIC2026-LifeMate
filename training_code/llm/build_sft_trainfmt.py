from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ISO = re.compile(r"\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2})?)?")
SENT_Q = re.compile(r"[^.!?\n]*\?")


def jl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jl(path: Path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _lit(v):

    if not isinstance(v, str):
        return v
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return v


def turn_results(messages: list[dict]) -> int:
    last = max(i for i, m in enumerate(messages) if m["role"] == "user")
    return min(sum(1 for m in messages[last + 1:] if m["role"] == "tool"), 3)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("regrade")
    s.add_argument("--packet", type=Path, required=True)
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--attempt-offset", type=int, default=0)
    s = sub.add_parser("assemble")
    s.add_argument("--packet", type=Path, required=True)
    s.add_argument("--samples", type=Path, nargs="+", required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--tokenizer", required=True)
    s = sub.add_parser("fill")
    s.add_argument("--packet", type=Path, required=True)
    s.add_argument("--manifest", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("final")
    s.add_argument("--rows", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--mask-share", type=float, default=0.168)
    s = sub.add_parser("check")
    s.add_argument("--rows", type=Path, required=True)
    s.add_argument("--tokenizer", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "regrade":
        res = regrade(a.packet, a.run, a.out, a.attempt_offset)
    elif a.cmd == "assemble":
        res = assemble(a.packet, a.samples, a.out, a.tokenizer)
    elif a.cmd == "fill":
        res = fill(a.packet, a.manifest, a.out)
    elif a.cmd == "final":
        res = final(a.rows, a.out, a.mask_share)
    else:
        res = check(a.rows, a.tokenizer)
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
