from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from lifemate.spoken import to_spoken


def cmd_assemble(a):
    best = {}
    for c in map(json.loads, filter(str.strip, open(a.checked, encoding="utf-8-sig"))):
        if c["ok"] and (c["key"] not in best or c["attempt"] < best[c["key"]]["attempt"]):
            best[c["key"]] = c
    st = collections.Counter()
    with open(a.out, "w", encoding="utf-8") as f:
        for r in map(json.loads, open(a.stress, encoding="utf-8")):
            if r["id"] in best:
                r["audio_text"] = best[r["id"]]["text"]
                r["_meta"]["utter_source"] = "llm"
            else:
                r["_meta"]["utter_source"] = "template"
            st[f"{r['_meta']['group']}/{r['_meta']['utter_source']}"] += 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(dict(sorted(st.items())), ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("packet")
    p.add_argument("--stress", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("check")
    c.add_argument("--stress", type=Path, required=True)
    c.add_argument("--responses", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("assemble")
    s.add_argument("--stress", type=Path, required=True)
    s.add_argument("--checked", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"packet": cmd_packet, "check": cmd_check, "assemble": cmd_assemble}[a.cmd](a)


if __name__ == "__main__":
    main()
