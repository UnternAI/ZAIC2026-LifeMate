from __future__ import annotations

import collections
import json
import time
from concurrent.futures import ThreadPoolExecutor


class _ChatTemplate:


    tok = None
    thinking = False

    def render(self, messages: list[dict], tools: list[dict], add_generation_prompt: bool = True) -> str:
        kw = dict(tools=tools, add_generation_prompt=add_generation_prompt, tokenize=False)
        try:
            return self.tok.apply_chat_template(messages, enable_thinking=self.thinking, **kw)
        except TypeError:
            return self.tok.apply_chat_template(messages, **kw)

    def count_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])


def load_tokenizer(path: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path)


class RemoteBackend(_ChatTemplate):


    def _one(self, prompt: str, max_tokens: int | None = None) -> str:
        body = {**self.body, "prompt": prompt, **({"max_tokens": max_tokens} if max_tokens else {})}
        for attempt in range(4):
            try:
                r = self.session.post(self.url, json=body, timeout=self.timeout)
                r.raise_for_status()
                return r.json()["choices"][0]["text"]
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))

    def generate(self, prompts: list[str], episodes=None) -> list[str]:
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(self._one, prompts))


    def generate_capped(self, prompts: list[str], max_tokens: int) -> list[str]:
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda p: self._one(p, max_tokens), prompts))


    def generate_capped_loop(self, prompts: list[str], max_tokens: int, n: int, k: int, w: int) -> list[dict]:
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda p: self._one_stream_loop(p, max_tokens, n, k, w), prompts))


THINK_CLOSE = "\n</think>\n\n"


class TemporalIR:


    def render(self, *a, **k):
        return self.base.render(*a, **k)

    def count_tokens(self, text: str) -> int:
        return self.base.count_tokens(text)


    def generate_capped(self, prompts: list[str], max_tokens: int) -> list[str]:
        with ThreadPoolExecutor(self.base.workers) as ex:
            return list(ex.map(lambda p: self._one(p, max_tokens), prompts))


    def generate_capped_loop(self, prompts: list[str], max_tokens: int, n: int, k: int, w: int) -> list[dict]:
        with ThreadPoolExecutor(self.base.workers) as ex:
            return list(ex.map(lambda p: self._one_loop(p, max_tokens, n, k, w), prompts))

    def generate(self, prompts: list[str], episodes=None) -> list[str]:
        return self.generate_capped(prompts, self.base.body["max_tokens"])


class BudgetForcing:


    def render(self, *a, **k):
        return self.base.render(*a, **k)

    def count_tokens(self, text: str) -> int:
        return self.base.count_tokens(text)

    def generate(self, prompts: list[str], episodes=None) -> list[str]:
        if self.loop:
            first = self.base.generate_capped_loop(prompts, self.think_budget, *self.loop)
            outs = [r["text"] for r in first]
        else:
            outs = self.base.generate_capped(prompts, self.think_budget)
        redo = []
        for i, (p, o) in enumerate(zip(prompts, outs)):
            self.stats["rounds"] += 1
            if not p.endswith("<think>\n"):
                continue
            lp = first[i]["loop"] if self.loop else None
            if lp is not None and "</think>" in self.tok.decode(first[i]["ids"][:lp["detected_at"]]):
                lp = None
            if lp is not None:
                cut = lp["kth_start"] if self.loop_cut == "kth" else lp["repeat_start"]
                pre = self.tok.decode(first[i]["ids"][:cut]).rstrip()
                redo.append((i, pre + THINK_CLOSE))
                self.stats["loop_cut"] += 1
                if episodes is not None and i < len(episodes):
                    episodes[i].hint_state.setdefault("loop_cut", []).append({**lp, "cut_at": cut, "mode": self.loop_cut})
                continue
            if "</think>" not in o:
                redo.append((i, o.rstrip() + THINK_CLOSE))
                self.stats["forced_close"] += 1
                if episodes is not None and i < len(episodes):
                    episodes[i].hint_state["budget_forced"] = episodes[i].hint_state.get("budget_forced", 0) + 1
            elif self.count_tokens(o) >= self.think_budget - 1:
                redo.append((i, o))
                self.stats["action_continue"] += 1
        if redo:
            conts = self.base.generate_capped([prompts[i] + pre for i, pre in redo], self.action_budget)
            for (i, pre), c in zip(redo, conts):
                outs[i] = pre + c
        return outs


class GoldBackend(_ChatTemplate):


    def __init__(self, tok=None, thinking: bool = True):
        self.tok, self.thinking = tok, thinking

    def render(self, messages: list[dict], tools: list[dict], add_generation_prompt: bool = True) -> str:
        if self.tok is not None:
            return super().render(messages, tools, add_generation_prompt)
        return json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False)

    def count_tokens(self, text: str) -> int:
        return super().count_tokens(text) if self.tok is not None else len(text) // 3


class ReplayBackend(_ChatTemplate):


    def __init__(self, tok, rounds: dict[str, list[dict]], thinking: bool = True):
        self.tok, self.thinking, self.rounds = tok, thinking, rounds
        self.prompts: dict[str, list[str]] = collections.defaultdict(list)

    def generate(self, prompts: list[str], episodes=None) -> list[str]:
        outs = []
        for p, ep in zip(prompts, episodes):
            sid = ep.item["id"]
            i = len(self.prompts[sid])
            self.prompts[sid].append(p)
            rs = self.rounds.get(sid, [])
            outs.append(rs[i]["output"] if i < len(rs) else "")
        return outs
