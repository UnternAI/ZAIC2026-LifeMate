from __future__ import annotations

import enum
import time
import traceback
from dataclasses import dataclass, field

from .config import ReactConfig
from .executor import ToolExecutor
from .types import LLM, Contract, Episode, Sample, Step, StopReason
from .vote import Voter
from .stats import backend_of


class Node(str, enum.Enum):
    GUARD = "guard"
    RENDER = "render"
    GENERATE = "generate"
    PARSE = "parse"
    ACT = "act"
    END = "end"


STEP_NODES = (Node.PARSE, Node.ACT)


@dataclass
class Round:
    """Scratch state of one round."""
    prompt: str | None = None
    output: str | None = None
    step: Step | None = None
    n_messages: int = 0
    path: list[str] = field(default_factory=list)


class ReactLoop:
    def __init__(self, llm: LLM, contract: Contract, executor: ToolExecutor, cfg: ReactConfig, trace: bool = False):
        self.llm, self.contract, self.executor, self.cfg, self.trace = llm, contract, executor, cfg, trace
        self.nodes = {Node.GUARD: self.guard, Node.RENDER: self.render_node, Node.GENERATE: self.generate,
                      Node.PARSE: self.parse, Node.ACT: self.act}
        self.started = 0.0
        self.voter = Voter(llm, contract, executor.catalog, cfg.vote_k, cfg.vote_budget) if cfg.vote_k > 1 else None


    def start(self, item: Sample, env, texts: dict[str, str]) -> Episode:
        query = texts[item["audio"]]
        ep = Episode(item=item, env=env, query=query, texts=texts, allowed=self.contract.allowed_tools(item))
        ep.messages.append({"role": "user", "content": query})
        return ep

    def run(self, ep: Episode, started: float | None = None) -> Episode:
        """Walk the graph until END. `started` (perf_counter) anchors the optional per-sample deadline."""
        self.started = time.perf_counter() if started is None else started
        rnd, node = Round(), Node.GUARD
        while node is not Node.END:
            rnd.path.append(node.value)
            entered, t0 = node.value, time.perf_counter()
            try:
                if node in STEP_NODES:
                    try:
                        node = self.nodes[node](ep, rnd)
                    except Exception:
                        ep.finish(StopReason.ERROR, traceback.format_exc(limit=2))
                        node = Node.END
                else:
                    node = self.nodes[node](ep, rnd)
            finally:
                ep.node_s[entered] = ep.node_s.get(entered, 0.0) + time.perf_counter() - t0
            if rnd.output is not None and node in (Node.GUARD, Node.END):
                self._close_round(ep, rnd)
                rnd = Round()
        return ep


    def guard(self, ep: Episode, rnd: Round) -> Node:
        if ep.done:
            return Node.END
        if self.cfg.deadline_s and time.perf_counter() - self.started > self.cfg.deadline_s:
            ep.finish(StopReason.DEADLINE, "deadline")
            return Node.END
        return Node.RENDER

    def render_node(self, ep: Episode, rnd: Round) -> Node:
        try:
            rnd.prompt = self.render(ep)
        except Exception as exc:
            ep.finish(StopReason.ERROR, f"render: {exc!r}")
            return Node.END
        if rnd.prompt is None:
            ep.finish(StopReason.CONTEXT, "prompt vượt context")
            return Node.END
        return Node.GENERATE

    def generate(self, ep: Episode, rnd: Round) -> Node:
        before, voted = self._generated(), ep.decoded_tokens
        default = getattr(self.llm, "think_budget", None)
        reduce = (self.cfg.sample_token_cap and ep.generated_tokens >= self.cfg.sample_token_cap
                  and self.cfg.thinking and self.cfg.think_budget)
        if reduce:
            ep.capped = True
            if isinstance(default, int):
                self.llm.think_budget = max(1, min(self.cfg.capped_think, self.cfg.think_budget))
        try:
            rnd.output = self.llm.generate([rnd.prompt], [ep])[0]
            if self.voter is not None:
                rnd.output = self.voter(ep, rnd.prompt, rnd.output)
        finally:
            if reduce and isinstance(default, int):
                self.llm.think_budget = default
        after = self._generated()
        if after is not None:
            ep.generated_tokens += after - (before or 0)
        elif self.voter is not None:
            ep.generated_tokens += ep.decoded_tokens - voted
        else:
            ep.generated_tokens += self.llm.count_tokens(rnd.output)
        rnd.n_messages = len(ep.messages)
        return Node.PARSE

    def _generated(self) -> int | None:
        usage = getattr(backend_of(self.llm), "usage", None)
        value = usage.get("generated_tokens") if isinstance(usage, dict) else None
        return value if isinstance(value, int) else None

    def parse(self, ep: Episode, rnd: Round) -> Node:
        ep.rounds += 1
        rnd.step = self.contract.parse(rnd.output)
        ep.messages.append(self.contract.assistant_message(rnd.step))
        if not rnd.step.calls:
            ep.finish(StopReason.ANSWERED)
            return Node.END
        return Node.ACT

    def act(self, ep: Episode, rnd: Round) -> Node:
        for call in rnd.step.calls:
            if ep.done:
                break
            result = self.executor.execute(ep, call)
            ep.messages.append({"role": "tool", "content": self.contract.observation(result)})
        if ep.rounds >= self.cfg.max_rounds and not ep.done:
            ep.finish(StopReason.MAX_ROUNDS)
        if (self.cfg.sample_token_cap and not ep.done
                and ep.generated_tokens > self.cfg.sample_token_cap + self.cfg.action_budget):
            ep.capped = True
            ep.finish(StopReason.TOKEN_CAP)
        return Node.GUARD


    def render(self, ep: Episode) -> str | None:
        budget = self.cfg.max_model_len - self.cfg.max_new_tokens
        while ep.level <= self.contract.max_level:
            prompt = self.llm.render(self.contract.messages(ep, ep.level), self.contract.tools(ep, ep.level))
            ep.prompt_tokens = self.llm.count_tokens(prompt)
            if ep.prompt_tokens <= budget:
                return prompt
            ep.level += 1
        return None

    def _close_round(self, ep: Episode, rnd: Round) -> None:
        if self.trace:
            ep.trace_rounds.append({"round": ep.rounds, "level": ep.level, "prompt_tokens": ep.prompt_tokens,
                                    "prompt": rnd.prompt, "output": rnd.output, "path": rnd.path,
                                    "new_messages": ep.messages[rnd.n_messages:]})
