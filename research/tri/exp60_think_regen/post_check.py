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


def same_value(claimed: str, res: str) -> bool:

    c, r = claimed.split()[0] if claimed else "", res
    dc, dr = re.search(r"\d{4}-\d{2}-\d{2}", claimed), re.search(r"\d{4}-\d{2}-\d{2}", r)
    hc, hr = re.search(r"(?<![\d:])(\d{1,2}):(\d{2})", claimed), re.search(r"(?<![\d:])(\d{1,2}):(\d{2})", r)
    if hc and hr:
        if (int(hc.group(1)), hc.group(2)) != (int(hr.group(1)), hr.group(2)):
            return False
        return not (dc and dr and dc.group(0) != dr.group(0))
    nc, nr = re.search(r"-?\d+", c), re.search(r"-?\d+", r)
    if nc and nr:
        return nc.group(0) == nr.group(0)
    return c.lower().rstrip(".,") in r.lower()


class LeakGate:


    def leak(self, sid, msgs, tools, reasoning) -> set:
        parts = [m.get("content") or "" for m in msgs]
        for m in msgs:
            for c in m.get("tool_calls") or []:
                parts.append(c["function"]["arguments"])
        parts += [json.dumps(t, ensure_ascii=False) for t in tools]
        ctx = set(self.norm(" ".join(parts)))
        ctx_tl = {self.toneless(t) for t in ctx}
        gold_only = self.gold.get(sid, set()) - ctx - NUM_WORDS - FILLERS
        return {w for w in gold_only & set(self.norm(reasoning)) if self.toneless(w) not in ctx_tl}


if __name__ == "__main__":
    main()
