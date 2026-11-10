from __future__ import annotations

import argparse
import collections
import copy
import importlib.util
import json
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
from families import ASK, FAMILIES, MIX, Case
from timewords import iso


def _load_stdlib(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_ask_shape = _load_stdlib("_exp16_ask_shape", ROOT / "modules" / "datagen" / "ask_shape.py")
_ask_derivable = _load_stdlib("_exp16_ask_derivable", ROOT / "modules" / "datagen" / "ask_derivable.py")
ask_shape_rejected = _ask_shape.ask_shape_rejected
askable_names = _ask_shape.askable_names
underivable_target = _ask_shape.underivable_target
_param_derivable = _ask_derivable._param_derivable
param_spec = _ask_derivable.param_spec
parse_profile = _ask_derivable.parse_profile
parse_time = _ask_derivable.parse_time
TimeTable = _ask_derivable.TimeTable

TZ = timezone(timedelta(hours=7))


def rnow(rng) -> datetime:
    d = datetime(2026, 11, 2, tzinfo=TZ) + timedelta(days=rng.randint(0, 50))
    return d.replace(hour=rng.randint(6, 21), minute=rng.choice([0, 10, 15, 20, 30, 40, 45, 50]))


class Checker:
    def __init__(self, zt, cat: dict, *, allow_multi_ask: bool = False, ask_all_required: bool = False):
        if allow_multi_ask:
            raise ValueError(
                "allow_multi is refused until the inference prompt supports more than one parameter name"
            )
        self.zt, self.cat = zt, cat
        self.allow_multi_ask = False
        self.ask_all_required = bool(ask_all_required)
        self.kinds = {t["name"]: t["kind"] for a in cat["apps"] for t in a["tools"]}
        self.specs = {t["name"]: t for a in cat["apps"] for t in a["tools"]}
        self.profile = {}
        self.table = TimeTable()

    def _ask_rejected(self, case: Case, calls: list, installed: list[str], results=None) -> bool:
        asks = [i for i, c in enumerate(calls) if c["name"] == ASK]
        if not asks:
            return False
        arguments = calls[asks[-1]]["arguments"]
        tool_name = arguments.get("tool_name")
        schema = (self.specs.get(tool_name, {}).get("parameters") or {})
        if self.ask_all_required:
            paired = []
            for index, call in enumerate(calls):
                if index >= asks[-1]:
                    break
                name = call.get("name")
                if results is not None and index < len(results):
                    paired.append((name, results[index]))
            tools = {name: type("Kind", (), {"kind": kind})() for name, kind in self.kinds.items()}
            props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
            derivable = set()
            for name in askable_names(schema):
                raw = props.get(name)
                spec = param_spec(name, raw) if isinstance(raw, dict) else None
                if _param_derivable(
                    spec, case.utter or "",
                    profile=self.profile, table=self.table,
                    tools=tools, results=paired,
                    exact=1,
                ):
                    derivable.add(name)
            needed, groups = underivable_target(schema, derivable)
        else:
            needed, groups = askable_names(schema), ()
        return (asks != [len(calls) - 1] or tool_name not in installed
                or ask_shape_rejected(
                    arguments.get("params"), needed, allow_multi=self.allow_multi_ask,
                    ask_all_required=self.ask_all_required, groups=groups))

    def replay(self, env: dict, calls: list):
        s = self.zt.Session("x", copy.deepcopy(env), self.cat)
        before = copy.deepcopy(s.states)
        return s, before, [s.call(c["name"], c["arguments"]) for c in calls]

    def check(self, case: Case, env: dict, installed: list[str]) -> tuple[str | None, dict]:
        meta = env.get("_meta") if isinstance(env.get("_meta"), dict) else {}
        if isinstance(meta.get("profile_section"), str) or isinstance(meta.get("time_table"), str):
            profile = meta.get("profile_section")
            table = meta.get("time_table")
            self.profile = parse_profile(profile) if isinstance(profile, str) else {}
            self.table = parse_time(table) if isinstance(table, str) else TimeTable()
        calls = case.calls
        s, before, results = self.replay(env, calls)
        for c, r in zip(calls, results):
            if r.get("ok") is False:
                return f"exec:{c['name']}:{r.get('error', '')[:40]}", {}
            if self.kinds.get(c["name"]) == "write" and r.get("done") is False:
                return f"noop:{c['name']}", {}
        full = s.get_state_hash()
        writes = [i for i, c in enumerate(calls) if self.kinds.get(c["name"]) == "write"]
        keys = [json.dumps(calls[i], sort_keys=True, ensure_ascii=False) for i in writes]
        if len(set(keys)) != len(keys):
            return "dup_write", {}
        for i in writes:
            s2, _, _ = self.replay(env, calls[:i] + calls[i + 1:])
            if s2.get_state_hash() == full:
                return f"redundant:{calls[i]['name']}", {}
        seen_ctx = json.dumps(env.get("_meta", {}), ensure_ascii=False)
        app_seen: dict[str, str] = collections.defaultdict(str)
        for c, r in zip(calls, results):
            props = (self.specs.get(c["name"], {}).get("parameters") or {}).get("properties") or {}
            for k, v in c["arguments"].items():
                xr = props.get(k, {}).get("x-ref")
                if xr and json.dumps(v, ensure_ascii=False) not in app_seen[xr.split(".")[0]] and json.dumps(v, ensure_ascii=False) not in seen_ctx:
                    return f"xref:{c['name']}.{k}", {}
            if self.kinds.get(c["name"]) == "read":
                app_seen[c["name"].split(".")[0]] += json.dumps(r, ensure_ascii=False)
        asks = [i for i, c in enumerate(calls) if c["name"] == ASK]
        if self._ask_rejected(case, calls, installed, results):
            return "ask_format", {}
        if case.behaviour == "ask" and not asks:
            return "ask_missing", {}
        if case.behaviour == "empty" and calls:
            return "empty_has_calls", {}
        if case.behaviour == "read_only" and writes:
            return "read_only_writes", {}
        if case.behaviour == "act" and not writes:
            return "act_no_write", {}
        final = {x: st for x, st in s.states.items() if st != before.get(x)}
        return None, {"results": results, "final": final, "hash": full}


if __name__ == "__main__":
    main()
