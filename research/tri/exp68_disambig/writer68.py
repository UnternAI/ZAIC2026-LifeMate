from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from writer_v1 import norm, numbers, text_of


def has_phrase(nt: str, k: str) -> bool:
    nk = norm(k)
    if f" {nk} " in nt:
        return True
    w = nk.split()
    return len(w) >= 4 and sum(f" {x} " in nt for x in w) >= 0.8 * len(w)


def groups(rows):
    g = collections.defaultdict(dict)
    for r in rows:
        g[r["_meta"]["quad"]][r["_meta"]["type"]] = r
    return g


def parse(t):
    try:
        return json.loads(t)
    except Exception:
        m = re.search(r"\{.*\}", t or "", re.S)
        try:
            return json.loads(m.group(0)) if m else None
        except Exception:
            return None


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, extra in (("packet", ["out"]), ("check", ["responses", "out"]), ("assemble", ["checked", "out"])):
        p = sub.add_parser(name)
        p.add_argument("--synth", type=Path, required=True)
        for e in extra:
            p.add_argument(f"--{e}", type=Path, required=True)
    a = ap.parse_args()
    {"packet": cmd_packet, "check": cmd_check, "assemble": cmd_assemble}[a.cmd](a)


if __name__ == "__main__":
    main()
