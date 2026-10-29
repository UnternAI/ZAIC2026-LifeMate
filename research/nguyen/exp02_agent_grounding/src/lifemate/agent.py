from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass, field

from .data import allowed_tools, user_audio_paths
from .prompt import dump_result, history_messages, system_prompt, tool_specs
from .fewshot import format_examples
from .toolcall import parse_output
from .grounding import annotate, check_call, number_note, seen_strings, now_of
from .skills import behaviour_skill, dependency_skill


@dataclass
class AgentConfig:
    max_rounds: int = 8
    max_calls: int = 10
    max_schema_errors: int = 3
    max_model_len: int = 16384
    max_new_tokens: int = 512
    result_limit: int = 3000
    fewshot_k: int = 3
    ground_annotate: bool = False
    ground_gate: bool = False
    ground_numbers: bool = False
    max_ground_rejects: int = 2
    skill_deps: bool = False
    skill_behav: bool = False


@dataclass
class Episode:
    item: dict
    env: object
    query: str
    texts: dict
    allowed: list[str]
    messages: list[dict] = field(default_factory=list)
    done: bool = False
    rounds: int = 0
    n_calls: int = 0
    schema_errors: int = 0
    seen: dict = field(default_factory=dict)
    error: str | None = None
    level: int = 0
    time_note: str = ""
    skill_note: str = ""
    analysis: dict = field(default_factory=dict)
    results: list = field(default_factory=list)
    ground_rejects: int = 0
    llm_s: float = 0.0
    prompt_s: float = 0.0


class Agent:
    def __init__(self, llm, catalog: dict[str, dict], cfg: AgentConfig, bank=None, exclude_self: bool = False):
        self.llm, self.catalog, self.cfg, self.bank, self.exclude_self = llm, catalog, cfg, bank, exclude_self


    def _render(self, ep: Episode) -> str | None:

        budget = self.cfg.max_model_len - self.cfg.max_new_tokens
        while ep.level <= 3:
            prompt = self.llm.render(*self.messages(ep, ep.level))
            if self.llm.count_tokens(prompt) <= budget:
                return prompt
            ep.level += 1
        return None


    def _ground(self, ep: Episode, name: str, args: dict) -> list[str]:

        tool = self.catalog.get(name, {})
        if not self.cfg.ground_gate or tool.get("kind") != "write" or ep.ground_rejects >= self.cfg.max_ground_rejects:
            return []
        return check_call(tool, args, seen_strings(ep.item, ep.results), ep.analysis, now_of(ep.item).date())
