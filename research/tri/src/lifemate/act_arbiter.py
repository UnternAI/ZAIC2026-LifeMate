from __future__ import annotations

import json

from .prompt import tool_specs
from .speech_verify import SPEECH_TOOL
from .toolcall import parse_output

ASK = "sys.ask_missing_info"

MAX_FORCE = 2
ACT_TOKENS = 64


def action_confidence(text: str, lp: dict) -> dict | None:

    key = '"action": "'
    k = text.find(key)
    offs, toks = lp.get("text_offset") or [], lp.get("token_logprobs") or []
    if k < 0 or not offs or len(offs) != len(toks):
        return None
    start, base = k + len(key), offs[0]
    pos = max((i for i, o in enumerate(offs) if o - base <= start), default=None)
    if pos is None or toks[pos] is None:
        return None
    import math
    top = (lp.get("top_logprobs") or [None] * len(toks))[pos] or {}
    return {"conf": round(math.exp(toks[pos]), 4), "tok": (lp.get("tokens") or [""] * len(toks))[pos],
            "top": {t: round(math.exp(v), 4) for t, v in top.items()}}


class ActArbiter:
    def __init__(self, base, act, agent, modes: set[str], min_conf: dict | None = None):

        self.base, self.act, self.agent, self.modes = base, act, agent, modes
        self.min_conf = min_conf or {}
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


        r = self.act if hasattr(self.act, "render") and getattr(self.act, "tok", None) is not None else self.base
        prompt = r.render(out, tool_specs(self.catalog, allowed))
        return prompt if self.count_tokens(prompt) + ACT_TOKENS <= self.agent.cfg.max_model_len else None

    def _kind(self, name: str) -> str:
        return "write" if self.catalog.get(name, {}).get("kind") == "write" else "read"


    def _decide(self, c: dict, a: dict | None, ep) -> str:

        if a is None:
            return "keep"
        ck, ak = c["kind"], a["kind"]
        forced_ok = ep.act_state["forced"] < MAX_FORCE
        ok = lambda mode: mode in self.modes and (a.get("conf") is None and not self.min_conf.get(mode)
                                                  or (a.get("conf") or 0) >= self.min_conf.get(mode, 0))
        if ok("done") and ck in ("write", "ask") and ak == "done":
            return "stop"
        if ok("cont") and ck == "done":
            if ak == "ask":
                return "ask"
            if ak in ("write", "read") and forced_ok:
                return "force"
        if ok("ask"):
            if ck == "write" and ak == "ask":
                return "ask"
            if ck == "ask" and ak in ("write", "read") and forced_ok:
                return "force"
        return "keep"
