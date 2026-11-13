"""Evaluated thinking budget and temporal resolver; local backend only."""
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


    def __init__(self, base, max_ir: int = 8, spoken: bool = False):
        if not hasattr(base, "_one_stop"):
            raise ValueError("--temporal-ir cần backend remote")
        self.base, self.max_ir, self.spoken = base, max_ir, spoken
        self.tok, self.thinking = base.tok, getattr(base, "thinking", True)
        self.stats = {"ir_resolved": 0, "ir_unparsed": 0}

    def render(self, *a, **k):
        return self.base.render(*a, **k)

    def count_tokens(self, text: str) -> int:
        return self.base.count_tokens(text)

    def _one(self, prompt: str, max_tokens: int) -> str:
        from modules.agent.v9.temporal_ir import now_from_prompt, resolve, resolve_ctx, rewrite_last
        out, used = "", 0
        now = now_from_prompt(prompt) if self.spoken else None
        solver = (lambda ex: resolve_ctx(ex, now)) if now is not None else resolve
        for _ in range(self.max_ir + 1):
            txt, _fin = self.base._one_stop(prompt + out, max(1, max_tokens - used), ["⟧"])
            out += txt
            used += len(self.tok(txt, add_special_tokens=False)["input_ids"])
            if not txt.endswith("⟧") or used >= max_tokens:
                break

            new = rewrite_last(prompt + out, solver)
            if new is None:
                self.stats["ir_unparsed"] += 1
                continue
            self.stats["ir_resolved"] += 1
            if new.startswith(prompt):
                old_len = len(out)
                out = new[len(prompt):]
                used += max(0, len(self.tok(out[old_len:], add_special_tokens=False)["input_ids"])) if len(out) > old_len else 0
        return out

    def generate_capped(self, prompts: list[str], max_tokens: int) -> list[str]:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.base.workers) as ex:
            return list(ex.map(lambda p: self._one(p, max_tokens), prompts))

    def _one_loop(self, prompt: str, max_tokens: int, n: int, k: int, w: int) -> dict:

        from modules.agent.v9.temporal_ir import now_from_prompt, resolve, resolve_ctx, rewrite_last
        out, used = "", 0
        now = now_from_prompt(prompt) if self.spoken else None
        solver = (lambda ex: resolve_ctx(ex, now)) if now is not None else resolve
        hist: list[int] = []
        for _ in range(self.max_ir + 1):
            r = self.base._one_stream_loop(prompt + out, max(1, max_tokens - used), n, k, w, stop=["⟧"], hist=hist)
            txt = r["text"]
            out += txt
            used += len(r["ids"]) - len(hist)
            if r["loop"] is not None:
                return {"text": out, "ids": r["ids"], "loop": r["loop"]}
            hist = r["ids"]
            if not txt.endswith("⟧") or used >= max_tokens:
                break
            new = rewrite_last(prompt + out, solver)
            if new is None:
                self.stats["ir_unparsed"] += 1
                continue
            self.stats["ir_resolved"] += 1
            if new.startswith(prompt):
                old = out
                out = new[len(prompt):]
                if len(out) > len(old):
                    used += len(self.tok(out[len(old):], add_special_tokens=False)["input_ids"])
                hist = self.tok(out, add_special_tokens=False)["input_ids"]
        return {"text": out, "ids": hist or self.tok(out, add_special_tokens=False)["input_ids"], "loop": None}

    def generate_capped_loop(self, prompts: list[str], max_tokens: int, n: int, k: int, w: int) -> list[dict]:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.base.workers) as ex:
            return list(ex.map(lambda p: self._one_loop(p, max_tokens, n, k, w), prompts))

    def generate(self, prompts: list[str], episodes=None) -> list[str]:
        return self.generate_capped(prompts, self.base.body["max_tokens"])


class BudgetForcing:


    def __init__(self, base, think_budget: int = 1024, action_budget: int = 512, record: bool = False,
                 loop: tuple | None = None, loop_cut: str = "kth"):

        self.base, self.think_budget, self.action_budget = base, think_budget, action_budget
        self.tok, self.thinking = getattr(base, "tok", None), getattr(base, "thinking", True)
        self.stats = {"rounds": 0, "forced_close": 0, "action_continue": 0, "loop_cut": 0}
        self.record, self.last_pieces = record, None
        if record and not hasattr(base, "generate_capped_tok"):
            raise ValueError("record cần backend remote (generate_capped_tok)")

        self.loop, self.loop_cut = loop, loop_cut
        if loop and (record or not hasattr(base, "generate_capped_loop")):
            raise ValueError("--loop-detect cần backend remote và không dùng chung với record")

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
