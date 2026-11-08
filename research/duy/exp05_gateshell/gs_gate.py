from __future__ import annotations

import json
from collections import Counter
from typing import Any, Optional

import gs_common
from codemode import RUN_CODE
from lifemate import ASK, SEP, GatedEnvironment, real_name
from tau2.data_model.message import ToolCall, ToolMessage

from gs_registry import Hook, flags, hook


class GateHook(Hook):
    def rewrite(self, gate: "GSGate", call: ToolCall) -> Optional[ToolCall]:

        return None

    def check(self, gate: "GSGate", call: ToolCall) -> Optional[str]:

        return None

    def annotate(self, gate: "GSGate", call: ToolCall, resp: Any, content: str) -> str:

        return content

    def block_reply(self, gate: "GSGate", call: ToolCall, why: str, msg: ToolMessage) -> Optional[ToolMessage]:

        return None


class GSGate(GatedEnvironment):
    def __init__(self, *a, hooks: Optional[list[GateHook]] = None, **kw):
        super().__init__(*a, **kw)
        self.hooks = list(hooks or [])
        self.fires: Counter = Counter()
        self.fire_log: list[dict] = []


    def report(self) -> dict:
        return {"fires": dict(self.fires), "fire_log": self.fire_log}


@hook
class AskCanon(GateHook):

    name = "ask_canon"
    order = 10

    @classmethod
    def enabled(cls, args) -> bool:
        return bool(getattr(args, "ask_canon", False))

    def rewrite(self, gate, call):
        if real_name(call.name) != ASK or not isinstance(call.arguments, dict):
            return None
        tn = call.arguments.get("tool_name")
        if not isinstance(tn, str) or SEP not in tn:
            return None
        return call.model_copy(update={"arguments": {**call.arguments, "tool_name": real_name(tn)}})
