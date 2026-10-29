from __future__ import annotations

import re
from typing import Any, Iterator, Optional

import gs_common
import budget
import gates
from lifemate import ASK, model_name
from tau2.data_model.message import AssistantMessage, UserMessage
from textcalls import parse_text_calls

from gs_agent import TurnHook
from gs_gate import GateHook
from gs_registry import flags, hook


NUDGES = {"empty": T_EMPTY, "source": T_SOURCE}


def consumers(gate) -> dict[str, set]:

    c = gate.__dict__.get("_g2_cons")
    if c is None:
        c = gate.__dict__["_g2_cons"] = {}
        installed = getattr(gate, "installed", None)
        for t in gate.catalog.values():
            if t.kind != "write" or (installed is not None and t.real not in installed):
                continue
            for p in t.props.values():
                if p.get("x-ref"):
                    for s in source_names(p.get("description") or ""):
                        c.setdefault(s, set()).add(t.real)
    return c


def list_leaves(x: Any) -> Iterator[list]:

    if isinstance(x, dict):
        for v in x.values():
            yield from list_leaves(v)
    elif isinstance(x, list):
        yield x


def only_empty_lists(result: Any) -> bool:
    if isinstance(result, dict) and result.get("ok") is False:
        return False
    leaves = list(list_leaves(result))
    return bool(leaves) and all(len(v) == 0 for v in leaves)


def source_trigger(gate, ep: list[dict], request: str) -> bool:
    cons = consumers(gate).get(ep[-1]["name"], set())
    return bool(cons) and not any(e["name"] in cons for e in ep) and not gates.INFO_CUE.search(request)


def empty_trigger(ep: list[dict]) -> bool:
    last = ep[-1]
    return bool(last["args"]) and only_empty_lists(last["result"])


def which_trigger(gate, ep: list[dict], request: str, mode: str = "both") -> Optional[str]:

    if not ep or ep[-1]["kind"] != "read":
        return None
    if mode in ("empty", "both") and empty_trigger(ep):
        return "empty"
    if mode in ("source", "both") and source_trigger(gate, ep, request):
        return "source"
    return None


@hook
class G2Recorder(GateHook):

    name, order = "g2_rec", 1

    @classmethod
    def enabled(cls, args) -> bool:
        return bool(getattr(args, "g2_stop_check", False)) and not gates.Recorder.enabled(args)

    def annotate(self, gate, call, resp, content):
        gates.Timeline.of(gate, self.sample).add(call.name, call.arguments or {}, resp)
        return content


@hook
class G2StopCheck(TurnHook):
    name, order = "g2_stop_check", 60

    @classmethod
    def enabled(cls, args) -> bool:
        return bool(getattr(args, "g2_stop_check", False))

    def __init__(self, args, sample):
        super().__init__(args, sample)
        self.request = gates.request_text(sample)
        self.mode = getattr(args, "g2_stop_check_trigger", "both")
        self.cap = getattr(args, "g2_stop_check_max_tokens", 512)
        self.fired = False
        self.events: list[dict] = []

    @staticmethod
    def _has_call(agent, msg) -> bool:
        return msg.is_tool_call() or (agent.text_tools is not None and "call>" in (msg.content or ""))

    @staticmethod
    def _names(out: AssistantMessage) -> list[str]:
        if out.tool_calls:
            return [c.name for c in out.tool_calls]
        try:
            return [n for n, _ in parse_text_calls(out.content or "")[0]]
        except Exception:
            return []


    def report(self) -> dict:
        return {"events": self.events}
