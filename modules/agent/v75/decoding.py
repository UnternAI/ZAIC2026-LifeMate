from __future__ import annotations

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


THINK_CLOSE = "\n</think>\n\n"


class TemporalIR:


    def render(self, *a, **k):
        return self.base.render(*a, **k)

    def count_tokens(self, text: str) -> int:
        return self.base.count_tokens(text)


    def generate_capped(self, prompts: list[str], max_tokens: int) -> list[str]:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.base.workers) as ex:
            return list(ex.map(lambda p: self._one(p, max_tokens), prompts))


    def generate_capped_loop(self, prompts: list[str], max_tokens: int, n: int, k: int, w: int) -> list[dict]:
        from concurrent.futures import ThreadPoolExecutor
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
        if self.record:
            first = self.base.generate_capped_tok(prompts, self.think_budget)
            outs = [r["text"] for r in first]
            self.last_pieces = [[{"ctx": "", **r}] for r in first]
        elif self.loop:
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
            if self.record:
                rs = self.base.generate_capped_tok([prompts[i] + pre for i, pre in redo], self.action_budget)
                for (i, pre), r in zip(redo, rs):
                    self.last_pieces[i].append({"ctx": pre, **r})
                conts = [r["text"] for r in rs]
            else:
                conts = self.base.generate_capped([prompts[i] + pre for i, pre in redo], self.action_budget)
            for (i, pre), c in zip(redo, conts):
                outs[i] = pre + c
        return outs
