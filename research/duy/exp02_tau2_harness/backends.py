from __future__ import annotations

import json

from lifemate import model_name, scalars
from tau2.data_model.message import AssistantMessage, ToolCall


def gold_rounds(calls: list[dict], results: list) -> list[list[dict]]:

    rounds, cur, cur_res = [], [], []
    for c, r in zip(calls, results):
        vals = {v for v in scalars(c.get("arguments") or {}, set()) if len(v) >= 3}
        if cur and any(v in json.dumps(x, ensure_ascii=False) for v in vals for x in cur_res):
            rounds.append(cur)
            cur, cur_res = [], []
        cur.append(c)
        cur_res.append(r)
    return rounds + ([cur] if cur else [])


def gold_program(calls: list[dict]) -> str:

    return "\n".join(f"r{i} = tools.{model_name(c['name'])}(**{c.get('arguments') or {}!r})" for i, c in enumerate(calls))


class GoldBackend:


    def __init__(self, sample: dict, mode: str = "json"):
        lab = sample["label"]
        self.mode = mode
        self.rounds = gold_rounds(lab["tool_calls"], lab["tool_results"])
        if mode != "json" and lab["tool_calls"]:
            self.rounds = [[{"name": "run_code", "arguments": {"code": gold_program(lab["tool_calls"])}}]]
        self.i = 0

    def __call__(self, messages, tools) -> AssistantMessage:
        if self.i >= len(self.rounds):
            return AssistantMessage(role="assistant", content="Xong.", cost=0.0)
        calls = [ToolCall(id=f"c{self.i}_{j}", name=model_name(c["name"]), arguments=c.get("arguments") or {})
                 for j, c in enumerate(self.rounds[self.i])]
        self.i += 1
        return AssistantMessage(role="assistant", tool_calls=calls, cost=0.0)
