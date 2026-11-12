from __future__ import annotations

import collections
import json
from dataclasses import dataclass
from types import SimpleNamespace

from .catalog import Catalog
from .types import ASK_TOOL, Contract, Episode, Step

ANSWER = "ANSWER"


@dataclass(frozen=True)
class Sampling:
    """Qwen3 thinking-mode sampling settings; `seed_base + j` seeds the j-th sample of every vote."""
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    seed_base: int = 1000

    def params(self, j: int) -> dict:
        return {"temperature": self.temperature, "top_p": self.top_p, "top_k": self.top_k, "seed": self.seed_base + j}


def action_key(step: Step, catalog: Catalog) -> str:
    """What a vote compares: tool names and non-fuzzy arguments, in call order; ANSWER for no call. Fuzzy (free-text)
    arguments are scored by similarity and vary in wording between samples, so they never split a vote."""
    if not step.calls:
        return ANSWER
    return json.dumps([[c.name, {k: v for k, v in c.arguments.items() if k not in catalog.fuzzy_args(c.name)}]
                       for c in step.calls], sort_keys=True, ensure_ascii=False)


def is_decisive(step: Step, catalog: Catalog) -> bool:
    return not step.calls or any(c.name == ASK_TOOL or catalog.kind(c.name) == "write" for c in step.calls)


def winner(keys: list[str]) -> tuple[str, collections.Counter]:
    """Most votes; a tie keeps greedy (keys[0]), otherwise the first key to reach the top count."""
    votes = collections.Counter(keys)
    top = max(votes.values())
    return (keys[0] if votes[keys[0]] == top else next(k for k in keys if votes[k] == top)), votes


def settled(keys: list[str], remaining: int) -> bool:
    """True when no outcome of `remaining` more votes can change `winner(keys)`."""
    win, votes = winner(keys)
    lead = votes[win]
    rivals = [votes[k] for k in votes if k != win] + [0]
    if win == keys[0]:
        return all(c + remaining <= lead for c in rivals)
    return all(c + remaining < lead for c in rivals)


class Voter:
    """Called by the loop's GENERATE node with the greedy output; returns the output the round keeps."""

    def __init__(self, llm, contract: Contract, catalog: Catalog, k: int, budget: int, sampling: Sampling = Sampling()):
        backend = llm
        while hasattr(backend, "base"):
            backend = backend.base
        if not hasattr(backend, "sampling"):
            raise ValueError("voting needs a backend with a sampling(**params) context")
        self.llm, self.contract, self.catalog = llm, contract, catalog
        self.k, self.budget, self.sample_params = k, budget, sampling

    def __call__(self, ep: Episode, prompt: str, output: str) -> str:
        g = self.llm.count_tokens(output)
        ep.decoded_tokens += g
        greedy = self.contract.parse(output)
        if not is_decisive(greedy, self.catalog):
            return output
        log = ep.hint_state.setdefault("vote", [])
        if ep.decoded_tokens + 2 * g > self.budget:
            log.append({"round": ep.rounds + 1, "skipped": "budget", "decoded": ep.decoded_tokens})
            return output
        outs, keys = [output], [action_key(greedy, self.catalog)]
        for j in range(1, self.k):
            if settled(keys, self.k - j) or (j >= 3 and ep.decoded_tokens + 2 * g > self.budget):
                break
            with self.llm.sampling(**self.sample_params.params(j)):
                o = self.llm.generate([prompt], [SimpleNamespace(hint_state={})])[0]
            ep.decoded_tokens += self.llm.count_tokens(o)
            outs.append(o)
            keys.append(action_key(self.contract.parse(o), self.catalog))
        win, votes = winner(keys)
        log.append({"round": ep.rounds + 1, "samples": len(outs) - 1, "distinct": len(votes), "top": votes[win],
                    "greedy_won": win == keys[0], "greedy": keys[0][:120], "winner": win[:120],
                    "decoded": ep.decoded_tokens})
        return outs[keys.index(win)]
