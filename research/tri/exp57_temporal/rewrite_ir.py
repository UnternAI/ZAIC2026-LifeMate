from __future__ import annotations

import argparse
import collections
import difflib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]
from teacher_r3 import rewrite_all


def norm_words(s: str) -> list[str]:
    return re.findall(r"\w+", STRIP_IR.sub(" ", s).lower())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("packet")
    p.add_argument("--post", type=Path, required=True)
    p.add_argument("--only-no-ir", action="store_true")
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("check")
    c.add_argument("--packet", type=Path, required=True)
    c.add_argument("--responses", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"packet": cmd_packet, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
