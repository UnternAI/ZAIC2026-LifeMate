from __future__ import annotations

import argparse
import importlib
import json
import os
import runpy
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from calctool import CALC_SPEC, CALC_TOOL, calc
from gates import g1_issue, g1_message, seen_text_of

ON = set(filter(None, os.environ.get("EXP12", "").split(",")))
MAX_CALC = 8

ALLOWED_OLD = '        allowed = allowed_tools(item) + ([SPEECH_TOOL] if self.cfg.speech_tool else [])\n'
ALLOWED_NEW = '        allowed = allowed_tools(item) + ([SPEECH_TOOL] if self.cfg.speech_tool else []) + _x12_allowed(self)\n'
CALC_OLD = '            elif name == SPEECH_TOOL and self.cfg.speech_tool:'


def x12_allowed(agent) -> list[str]:
    if "calc" not in ON:
        return []
    agent.catalog[CALC_TOOL] = CALC_SPEC
    return [CALC_TOOL]


def x12_g1(agent, ep, name, args, key):
    if "g1" not in ON or agent.catalog.get(name, {}).get("kind") != "write" or not isinstance(args, dict):
        return None
    blocked = ep.__dict__.setdefault("_x12_g1_blocked", set())
    if key in blocked:
        return None
    last = max(i for i, m in enumerate(ep.messages) if m["role"] == "assistant")
    seen = (json.dumps([ep.item.get("context"), ep.item.get("history")], ensure_ascii=False) + "\n"
            + seen_text_of(ep.messages[:last] + ep.messages[last + 1:]))
    request = next((m["content"] for m in ep.messages if m["role"] == "user"), "")
    issue = g1_issue(name, args, agent.catalog[name], seen, ep.__dict__.get("_x12_results", []), request)
    if issue is None:
        return None
    blocked.add(key)
    _log(id=ep.item["id"], event="g1_block", tool=name, arg=issue[0], value=issue[1])
    return {"ok": False, "error": g1_message(name, *issue)}


def overlay_agent() -> None:
    import lifemate
    spec = importlib.util.find_spec("lifemate.agent")
    src = Path(spec.origin).read_text(encoding="utf-8")
    seams = [(ALLOWED_OLD, ALLOWED_NEW), (CALC_OLD, CALC_NEW), (G1_OLD, G1_NEW)]
    assert all(src.count(o) == 1 for o, _ in seams), "tri agent.py changed: update the exp12 seams"
    for old, new in seams:
        src = src.replace(old, new)
    mod = types.ModuleType("lifemate.agent")
    mod.__file__, mod.__package__ = spec.origin, "lifemate"
    mod.__dict__.update(_x12_allowed=x12_allowed, _x12_calc=x12_calc, _x12_calc_on="calc" in ON,
                        _x12_calc_name=CALC_TOOL, _x12_g1=x12_g1)
    sys.modules["lifemate.agent"] = mod
    exec(compile(src, spec.origin, "exec"), mod.__dict__)
    sys.modules["lifemate"].agent = mod


if __name__ == "__main__":
    main()
