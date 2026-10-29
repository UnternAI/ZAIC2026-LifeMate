from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import gs_common
from gs_common import holdout0_ids

import gates
import gs_registry
from g2_stop_check import which_trigger

TEXT_STOPS = {"agent_stop", "user_stop"}
MAX_ROUNDS = 4


def pct(x, n):
    return round(100 * x / max(n, 1), 3)


class Driver:


    def __init__(self, sample, catalog, rounds, stopped, policy):
        self.sample, self.catalog, self.rounds, self.stopped, self.policy = sample, catalog, rounds, stopped, policy
        self.queue: list[list[dict]] = []
        self.nudges: list[dict] = []

    @staticmethod
    def calls_msg(calls, tag):
        from lifemate import model_name
        from tau2.data_model.message import AssistantMessage, ToolCall
        return AssistantMessage(role="assistant", cost=0.0, tool_calls=[
            ToolCall(id=f"{tag}_{i}", name=model_name(c["name"]), arguments=c.get("arguments") or {})
            for i, c in enumerate(calls)])

    @staticmethod
    def text_msg(t="Xong."):
        from tau2.data_model.message import AssistantMessage
        return AssistantMessage(role="assistant", content=t, cost=0.0)

    def remaining(self, agent) -> list[int]:

        from common.scoring import call_match
        lab = self.sample["label"]
        ex = [e for e in gates.Timeline.of(agent.genv, self.sample).evs if e["src"] == "episode"]
        used = set()
        for e in ex:
            for j, gc in enumerate(lab["tool_calls"]):
                if j not in used and call_match({"name": e["name"], "arguments": e["args"]}, gc, self.catalog):
                    used.add(j)
                    break
        return [j for j in range(len(lab["tool_calls"])) if j not in used]

    def rem_kinds(self, idx: list[int]) -> str:

        from lifemate import ASK
        names = [self.sample["label"]["tool_calls"][j]["name"] for j in idx]
        if any(n == ASK for n in names):
            return "ask"
        if any((self.catalog.get(n) or {}).get("kind") == "write" for n in names):
            return "write"
        return "read" if names else "none"

    def oracle_rounds(self, idx: list[int]) -> list[list[dict]]:
        from backends import gold_rounds
        lab = self.sample["label"]
        return gold_rounds([lab["tool_calls"][j] for j in idx], [lab["tool_results"][j] for j in idx])

    def respond(self, agent, req):
        if req.purpose == "planner":
            if req.turn < len(self.rounds):
                return self.calls_msg(self.rounds[req.turn], f"r{req.turn}")
            if self.queue:
                return self.calls_msg(self.queue.pop(0), f"o{req.turn}")
            return self.text_msg()
        assert req.purpose == "stopcheck", req.purpose
        from tau2.utils.llm_utils import to_litellm_messages
        to_litellm_messages(req.messages)
        idx = self.remaining(agent)
        self.nudges.append({"text": req.messages[-1].content[:40], "max_tokens": req.kwargs.get("max_tokens"),
                            "thinking": req.kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"],
                            "n_messages": len(req.messages), "lacks": self.rem_kinds(idx)})
        if self.policy == "oracle":
            rnds = self.oracle_rounds(idx)
            if rnds:
                self.queue = rnds[1:]
                return self.calls_msg(rnds[0], "o")
        return self.text_msg()


_CUR: list = [None]


def _install_fake_llm():
    import gs_agent

    def fake(self, req):
        msg = _CUR[0].respond(self, req)
        self.ledger.book(req, msg)
        return msg

    orig = gs_agent.GSAgent.call_llm
    gs_agent.GSAgent.call_llm = fake
    return orig


def split_flags(flags: list[str]) -> tuple[list[str], list[str]]:

    base, skip = [], False
    for f in flags:
        if skip:
            skip = False
            continue
        if f.startswith("--g2-"):
            skip = f in ("--g2-stop-check-trigger", "--g2-stop-check-max-tokens")
            continue
        base.append(f)
    return flags, base


def build_cfg(flags: list[str], modules: str):
    gs_registry.load_modules(modules)
    ap = argparse.ArgumentParser()
    gs_registry.add_flags(ap)
    return gs_registry.build(ap.parse_args(flags))


if __name__ == "__main__":
    sys.exit(main())
