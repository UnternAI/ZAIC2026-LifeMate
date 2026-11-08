from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

from checks import BLOCK, C2_NUDGE

ASK = "sys.ask_missing_info"
LIST = "kilnshelf.list_shelves"
HEAT = "kilnshelf.set_heat"


def state_hash(calls) -> str:
    writes = [item for item in calls if (CATALOG.get(item["name"]) or {}).get("kind") == "write"]
    blob = json.dumps(writes, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


class ShelfEnv:
    def __init__(self):
        self.calls = []

    def validate(self, name, args):
        spec = CATALOG.get(name)
        if spec is None:
            return {"ok": False, "error": "unknown tool"}
        params = spec["parameters"]
        args = args or {}
        for key in params.get("required") or []:
            if key not in args:
                return {"ok": False, "error": f"missing {key}"}
        for key, value in args.items():
            prop = (params.get("properties") or {}).get(key)
            if not isinstance(prop, dict):
                continue
            if "enum" in prop and value not in prop["enum"]:
                return {"ok": False, "error": "enum"}
            if prop.get("type") == "integer" and not isinstance(value, int):
                return {"ok": False, "error": "type"}
            if isinstance(value, int) and prop.get("maximum") is not None and value > prop["maximum"]:
                return {"ok": False, "error": "maximum"}
        return {"ok": True}

    def call(self, name, args):
        self.calls.append({"name": name, "arguments": dict(args or {})})
        if name == LIST:
            return {"ok": True, "shelves": [{"shelf_ref": "KS-1", "heat": 20}, {"shelf_ref": "KS-2", "heat": 20}]}
        return {"ok": True, "done": True}

    def get_tool_calls(self):
        return list(self.calls)

    def get_state_hash(self):
        return state_hash(self.calls)


class StubLLM:
    def __init__(self, scenario):
        self.scenario = scenario
        self.rounds = 0

    def render(self, messages, tools):
        return "prompt"

    def count_tokens(self, prompt):
        return 1


    def _next(self, ep) -> str:
        scenario = self.scenario
        messages = ep.messages
        if messages and messages[-1].get("role") == "tool" and BLOCK in (messages[-1].get("content") or ""):
            listen = scenario["listen"]
            if listen == "always" or (listen == "after_nudge" and ep.__dict__.get("_h27_c2_used")):
                return scenario["after_block"]
        if _fresh_nudge(messages):
            return scenario["after_nudge"]
        produced = sum(1 for message in messages if message.get("role") == "assistant" and message.get("tool_calls"))
        plan = scenario["plan"]
        return plan[produced] if produced < len(plan) else STOP


def _fresh_nudge(messages) -> bool:
    nudge_at = None
    for index, message in enumerate(messages):
        if message.get("role") == "user" and C2_NUDGE[:24] in (message.get("content") or ""):
            nudge_at = index
    if nudge_at is None:
        return False
    return not any(message.get("role") == "assistant" for message in messages[nudge_at + 1:])


def suite(checks: str) -> list[dict]:
    return [run_case(scenario_id, checks) for scenario_id in SCENARIOS]
