from __future__ import annotations

import json
import time

from .toolcall import parse_output


def canon(o) -> str:
    return json.dumps(o, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def raw(o) -> str:
    return json.dumps(o, ensure_ascii=False, separators=(",", ":"))


def function_schemas(allowed: list[str], catalog: dict) -> list[dict]:
    return [{"type": "function", "function": {"name": n, "description": "[" + catalog[n]["kind"] + "] " + catalog[n].get("description", ""),
                                              "parameters": catalog[n]["parameters"]}} for n in sorted(allowed) if n in catalog]


def _strings(o, out: set):
    if isinstance(o, dict):
        for v in o.values():
            _strings(v, out)
    elif isinstance(o, list):
        for v in o:
            _strings(v, out)
    elif isinstance(o, str):
        out.add(o)


class NativeAgent:


    def __init__(self, backend, catalog: dict, max_rounds: int = 12, max_calls: int = 12, deadline_s: float = 30.0):
        self.backend, self.catalog = backend, catalog
        self.max_rounds, self.max_calls, self.deadline_s = max_rounds, max_calls, deadline_s
