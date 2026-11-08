from __future__ import annotations

import json
import time

from lifemate import agent as tri_agent
from lifemate.prompt import dump_result
from lifemate.speech_verify import SPEECH_TOOL
from lifemate.toolcall import parse_output


class CoreAgent(tri_agent.Agent):
    roles: list = []
    deadline_s: float = 0.0
    deadline_wall: bool = False

    def _over_deadline(self, ep) -> bool:
        if not self.deadline_s:
            return False
        used = time.perf_counter() - ep.__dict__["_t0"] if self.deadline_wall else ep.llm_s + ep.prompt_s
        return used > self.deadline_s


    def messages(self, ep, level: int = 0):
        msgs, tools = super().messages(ep, level)
        for r in self.roles:
            msgs = r.messages(self, ep, msgs, level)
        return msgs, tools

    def start(self, item, env, texts):
        t0 = time.perf_counter()
        ep = super().start(item, env, texts)
        ep.__dict__["_t0"] = t0
        for r in self.roles:
            extra = r.tools(self, ep)
            ep.allowed += [t for t in extra if t not in ep.allowed]
        suffix = "".join(r.user_suffix(self, ep) for r in self.roles)
        if suffix:
            ep.messages[0] = {**ep.messages[0], "content": ep.messages[0]["content"] + suffix}
        return ep


    def _internal(self, ep, name, args):
        for r in self.roles:
            res = r.internal(self, ep, name, args)
            if res is not None:
                return res
        return None

    def _gate(self, ep, name, args, key):
        for r in self.roles:
            msg = r.gate(self, ep, name, args, key)
            if msg is not None:
                return msg
        return None
