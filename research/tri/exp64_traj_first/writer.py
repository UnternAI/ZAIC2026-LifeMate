from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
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


def cmd_assemble(a):
    best = {}
    for c in map(json.loads, filter(str.strip, open(a.checked, encoding="utf-8-sig"))):
        if c["ok"] and (c["key"] not in best or c["attempt"] < best[c["key"]]["attempt"]):
            best[c["key"]] = c
    st = collections.Counter()
    with open(a.out, "w", encoding="utf-8") as f:
        for r in map(json.loads, open(a.synth, encoding="utf-8")):
            src = "llm" if r["id"] in best else "template"
            if src == "llm":
                r["audio_text"] = best[r["id"]]["text"]
            r["_meta"]["utter_source"] = src
            st[f"{r['_meta']['type']}/{src}"] += 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(dict(sorted(st.items())), ensure_ascii=False, indent=1))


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
