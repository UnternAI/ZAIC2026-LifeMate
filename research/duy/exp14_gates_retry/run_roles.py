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
from roles import call_key, empty_lookup, g3_issue, ok, r1_merge, retry_args

ON = set(filter(None, os.environ.get("EXP14", "").split(",")))

G3_OLD = '                elif not v["ok"]:\n'


AFTER_NEW = AFTER_OLD + '                    result = _x14_after(self, ep, name, args, key, result)\n'


def x14_g3(agent, ep, name, args, key):
    if "g3" not in ON:
        return None
    blocked = ep.__dict__.setdefault("_x14_g3_blocked", set())
    if key in blocked:
        return None
    msg = g3_issue(name, args, agent.catalog.get(name, {}), ep.__dict__.get("_x14_done", set()))
    if msg is None:
        return None
    blocked.add(key)
    _log(id=ep.item["id"], event="g3_block", tool=name)
    return {"ok": False, "error": msg}


def x14_after(agent, ep, name, args, key, result):
    schema = agent.catalog.get(name, {})
    if schema.get("kind") == "write" and ok(result):
        ep.__dict__.setdefault("_x14_done", set()).add(call_key(name, args))
    if "r1" in ON and schema.get("kind") == "read" and empty_lookup(result):
        rargs = retry_args(args, schema)
        if rargs is not None and call_key(name, rargs) != key:
            second = ep.env.call(name, rargs)
            ep.n_calls += 1
            _log(id=ep.item["id"], event="r1_retry", tool=name, args=args, retry=rargs,
                 hit=not empty_lookup(second))
            return r1_merge(result, rargs, second)
    return result


def overlay_agent() -> None:
    import lifemate
    spec = importlib.util.find_spec("lifemate.agent")
    src = Path(spec.origin).read_text(encoding="utf-8")
    seams = [(G3_OLD, G3_NEW), (AFTER_OLD, AFTER_NEW)]
    assert all(src.count(o) == 1 for o, _ in seams), "tri agent.py changed: update the exp14 seams"
    for old, new in seams:
        src = src.replace(old, new)
    mod = types.ModuleType("lifemate.agent")
    mod.__file__, mod.__package__ = spec.origin, "lifemate"
    mod.__dict__.update(_x14_g3=x14_g3, _x14_after=x14_after)
    sys.modules["lifemate.agent"] = mod
    exec(compile(src, spec.origin, "exec"), mod.__dict__)
    sys.modules["lifemate"].agent = mod


if __name__ == "__main__":
    main()
