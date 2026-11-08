from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
O = REPO / "outputs" / "duy_exp12"
EXPR = re.compile(r"<parameter=expr>\n(.*?)\n</parameter>", re.S)
ID_RE = re.compile(r"(?<![\w.])[a-z]+(?:_[a-z0-9]+)*_[a-z]*\d[a-z0-9]*(?![\w])")
PROTO = re.compile(r"rationale|protocol|teacher|gold|training data|system prompt", re.I)


def trained_thinking(row: dict) -> str:
    segs = row["segments"]
    if len(segs) != 2 or not segs[1][1]:
        return ""
    head, sep, _ = segs[1][0].partition("\n</think>")
    return head.strip() if sep else ""


def main() -> int:
    path = Path(sys.argv[1])
    rules = {}
    for r in map(json.loads, open(O / "rule_records.jsonl", encoding="utf-8")):
        for c in r["calls"]:
            rules[(r["id"], c["expr"])] = r
    tools = {}
    for m in map(json.loads, open(O / "mined.jsonl", encoding="utf-8")):
        tools[(m["id"], m["step"])] = m["tool"]
    st, bad, openings = Counter(), 0, Counter()
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        kind = row["kind"]
        if kind == "v5d":
            continue
        th = trained_thinking(row)
        st[(kind, "rows")] += 1
        if not th:
            st[(kind, "empty")] += 1
            continue
        openings[" ".join(th.split()[:6])] += 1
        prompt = row["segments"][0][0]
        if PROTO.search(th):
            st[(kind, "protocol_words")] += 1
        if any(x not in prompt for x in ID_RE.findall(th)):
            st[(kind, "unseen_id")] += 1
        if kind in ("calc", "g1_calc"):
            action = row["segments"][1][0]
            exprs = EXPR.findall(action)
            rec = rules.get((row["id"].split("#")[0], exprs[0])) if exprs else None
            if rec is None:
                st[(kind, "no_record")] += 1
                continue
            vals = [t["value"] for t in rec["targets"]]
            if any(v in th or (v[:10] in th and v[11:16] in th) for v in vals):
                st[(kind, "leaks_value")] += 1
                bad += 1
            tool = tools.get((rec["id"], rec["step"]), "")
            if tool and (tool in th or tool.replace(".", "__") in th):
                st[(kind, "names_write")] += 1
                bad += 1
            if not re.search(r"calc|compute", th, re.I):
                st[(kind, "no_calc_word")] += 1
    for (kind, what), n in sorted(st.items()):
        print(f"{kind:9s} {what:15s} {n}")
    if openings:
        top, n = openings.most_common(1)[0]
        print(f"thinking rows {sum(openings.values())}; top 6-word opening share {n / sum(openings.values()):.0%}: {top!r}")
    print("GATE", "FAIL" if bad else "PASS", f"({bad} blocking findings)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
