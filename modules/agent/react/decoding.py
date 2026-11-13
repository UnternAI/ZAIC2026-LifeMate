from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable

THINK_CLOSE = "\n</think>\n\n"
Rewriter = Callable[[str], "str | None"]


class _Wrapper:
    def __init__(self, base):
        self.base = base
        self.tok, self.thinking = getattr(base, "tok", None), getattr(base, "thinking", True)

    def render(self, *a, **k):
        return self.base.render(*a, **k)

    def count_tokens(self, text: str) -> int:
        return self.base.count_tokens(text)

    def sampling(self, **params):
        return self.base.sampling(**params)


class MarkerResolver(_Wrapper):
    """Deterministic computation inside generation: generate until `stop`, let `rewriter_for(prompt)` rewrite the text
    (e.g. append " = <result>" to a ⟦…⟧ expression), then continue — at most `max_rewrites` times, within the same
    token budget. An unparsable expression is left as written. Place BELOW BudgetForcing."""

    def __init__(self, base, rewriter_for: Callable[[str], Rewriter], stop: str = "⟧", max_rewrites: int = 8):
        if not hasattr(base, "_one_stop"):
            raise ValueError("MarkerResolver needs a backend that stops on a string (_one_stop)")
        super().__init__(base)
        self.rewriter_for, self.stop, self.max_rewrites = rewriter_for, stop, max_rewrites
        self.stats = {"ir_resolved": 0, "ir_unparsed": 0}

    def _ntok(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def _one(self, prompt: str, max_tokens: int) -> str:
        out, used, rewrite = "", 0, self.rewriter_for(prompt)
        for _ in range(self.max_rewrites + 1):
            txt, _finish = self.base._one_stop(prompt + out, max(1, max_tokens - used), [self.stop])
            out += txt
            used += self._ntok(txt)
            if not txt.endswith(self.stop) or used >= max_tokens:
                break
            new = rewrite(prompt + out)
            if new is None:
                self.stats["ir_unparsed"] += 1
                continue
            self.stats["ir_resolved"] += 1
            if new.startswith(prompt):
                old_len = len(out)
                out = new[len(prompt):]
                used += max(0, self._ntok(out[old_len:])) if len(out) > old_len else 0
        return out

    def _one_loop(self, prompt: str, max_tokens: int, n: int, k: int, w: int) -> dict:
        """As `_one`, with repetition detection whose window spans segments (`hist` = ids generated so far)."""
        out, used, rewrite = "", 0, self.rewriter_for(prompt)
        hist: list[int] = []
        for _ in range(self.max_rewrites + 1):
            r = self.base._one_stream_loop(prompt + out, max(1, max_tokens - used), n, k, w, stop=[self.stop], hist=hist)
            txt = r["text"]
            out += txt
            used += len(r["ids"]) - len(hist)
            if r["loop"] is not None:
                return {"text": out, "ids": r["ids"], "loop": r["loop"]}
            hist = r["ids"]
            if not txt.endswith(self.stop) or used >= max_tokens:
                break
            new = rewrite(prompt + out)
            if new is None:
                self.stats["ir_unparsed"] += 1
                continue
            self.stats["ir_resolved"] += 1
            if new.startswith(prompt):
                old = out
                out = new[len(prompt):]
                if len(out) > len(old):
                    used += self._ntok(out[len(old):])
                hist = self.tok(out, add_special_tokens=False)["input_ids"]
        return {"text": out, "ids": hist or self.tok(out, add_special_tokens=False)["input_ids"], "loop": None}

    def _map(self, fn, prompts):
        if getattr(self.base, "workers", 1) == 1:
            return [fn(p) for p in prompts]
        with ThreadPoolExecutor(self.base.workers) as ex:
            return list(ex.map(fn, prompts))

    def generate_capped(self, prompts: list[str], max_tokens: int) -> list[str]:
        return self._map(lambda p: self._one(p, max_tokens), prompts)

    def generate_capped_loop(self, prompts: list[str], max_tokens: int, n: int, k: int, w: int) -> list[dict]:
        return self._map(lambda p: self._one_loop(p, max_tokens, n, k, w), prompts)

    def generate(self, prompts: list[str], episodes=None) -> list[str]:
        return self.generate_capped(prompts, self.base.max_new_tokens)


class BudgetForcing(_Wrapper):


    def __init__(self, base, think_budget: int = 1024, action_budget: int = 512, loop: tuple | None = None,
                 loop_cut: str = "kth"):
        super().__init__(base)
        self.think_budget, self.action_budget, self.loop, self.loop_cut = think_budget, action_budget, loop, loop_cut
        self.stats = {"rounds": 0, "forced_close": 0, "action_continue": 0, "loop_cut": 0}
        if loop and not hasattr(base, "generate_capped_loop"):
            raise ValueError("loop detection needs a backend with generate_capped_loop")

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
