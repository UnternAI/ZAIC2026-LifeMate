from __future__ import annotations

import argparse
import importlib.util
import json
import os
import runpy
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from checks import C2_NUDGE, evidence_parts, fidelity_issue, unresolved_block


C2_OLD = "            msg = self._review_final(ep)\n"
C2_NEW = "            msg = self._review_final(ep) or _h27_c2(self, ep)\n"


def mode() -> str:
    return os.environ.get("HAU_EXP27", "off") or "off"


def h27_c1(agent, ep, name, args, key):
    if mode() not in ("c1", "c3"):
        return None
    blocked = ep.__dict__.setdefault("_h27_blocked", set())
    if key in blocked:
        return None
    xref_text, number_text = evidence_parts(ep)
    issue = fidelity_issue(agent.catalog, name, args if isinstance(args, dict) else {}, xref_text, number_text, ep.query or "")
    if issue is None:
        return None
    blocked.add(key)
    _log("c1_block", code=issue[0], tool=name)
    return {"ok": False, "error": issue[1]}


def h27_c2(agent, ep):
    if mode() not in ("c2", "c3"):
        return None
    if ep.__dict__.get("_h27_c2_used") or not unresolved_block(ep):
        return None
    ep.__dict__["_h27_c2_used"] = True
    _log("c2_nudge")
    return C2_NUDGE


if __name__ == "__main__":
    main()
