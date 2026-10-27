from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lifemate as L
from askgate import ALL_TRIGGERS, ASK, AskGate, display_name, fold, has_phrase, value_class


def pick_record(gate: AskGate, ref: str):

    entry = gate.ref_list(ref)
    if entry is None:
        return None, "no_read"
    recs = [r for r in entry["records"] if r.get("id") is not None]
    if not recs:
        return None, "empty"
    qs = gate._queries(entry)
    for r in recs:
        if gate.key(display_name(r) or "") in qs:
            return r, "query"
    for r in recs:
        n = gate.key(display_name(r) or "")
        if n and has_phrase(gate.req, n):
            return r, "text"
    best, best_len = None, 0
    for r in recs:
        g = gate.best_phrase(gate.key(display_name(r) or ""), gate.req)
        if len(gate._content(g)) > best_len:
            best, best_len = r, len(gate._content(g))
    if best is not None:
        return best, "partial"
    return recs[0], "first"


def pick_field(gate: AskGate, desc: str):

    words = set(fold(desc).split())
    for e in reversed(gate.lists):
        recs = e["records"]
        fields = [k for k in {k for r in recs for k in r} if k != "id" and fold(k) in words]
        if not fields:
            continue
        for r in recs:
            n = gate.key(display_name(r) or "")
            if n and has_phrase(gate.req, n) and isinstance(r.get(fields[0]), str):
                return r, fields[0]
    return None, None


def gold_replay(argv: list[str]) -> None:

    import eval6
    import harness6

    orig = harness6.GatedEnvironment6.__init__

    def init(self, *a, ext, sample, request_text, **kw):
        orig(self, *a, ext=ext, sample=sample, request_text=request_text, **kw)
        if self.ask_gate is not None:
            self.ask_gate = AskGate(ext.askgate, self.catalog, sample.get("history") or [], request_text=request_text)

    harness6.GatedEnvironment6.__init__ = init
    sys.argv = ["eval6.py"] + argv
    eval6.main()


if __name__ == "__main__":
    main()
