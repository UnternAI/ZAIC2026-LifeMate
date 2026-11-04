from __future__ import annotations

import json

from .prompt import tool_specs
from .speech_verify import SPEECH_TOOL
from .toolcall import parse_output

ASK = "sys.ask_missing_info"

MAX_FORCE = 2
ACT_TOKENS = 64


class ActArbiter:
    def __init__(self, base, act, agent, modes: set[str]):
        self.base, self.act, self.agent, self.modes = base, act, agent, modes
        self.catalog = agent.catalog

    def render(self, *a, **k):
        return self.base.render(*a, **k)

    def count_tokens(self, text: str) -> int:
        return self.base.count_tokens(text)


    def _act_prompt(self, ep) -> str | None:

        msgs, out, skip = self.agent.messages(ep)[0], [], False
        for m in msgs:
            if skip and m["role"] == "tool":
                skip = False
                continue
            names = [c["function"]["name"] for c in m.get("tool_calls") or []]
            if names and all(n == SPEECH_TOOL for n in names):
                skip = True
                continue
            out.append(m)
        allowed = [t for t in ep.allowed if t != SPEECH_TOOL]
        prompt = self.base.render(out, tool_specs(self.catalog, allowed))
        return prompt if self.count_tokens(prompt) + ACT_TOKENS <= self.agent.cfg.max_model_len else None

    def _kind(self, name: str) -> str:
        return "write" if self.catalog.get(name, {}).get("kind") == "write" else "read"


    def _decide(self, c: dict, a: dict | None, ep) -> str:

        if a is None:
            return "keep"
        ck, ak = c["kind"], a["kind"]
        forced_ok = ep.act_state["forced"] < MAX_FORCE
        if "done" in self.modes and ck in ("write", "ask") and ak == "done":
            return "stop"
        if "cont" in self.modes and ck == "done":
            if ak == "ask":
                return "ask"
            if ak in ("write", "read") and forced_ok:
                return "force"
        if "ask" in self.modes:
            if ck == "write" and ak == "ask":
                return "ask"
            if ck == "ask" and ak in ("write", "read") and forced_ok:
                return "force"
        return "keep"
