from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass, field

from .data import allowed_tools, user_audio_paths
from .prompt import dump_result, history_messages, system_prompt, tool_specs
from .fewshot import format_examples
from .toolcall import parse_output


@dataclass
class AgentConfig:
    max_rounds: int = 8
    max_calls: int = 10
    max_schema_errors: int = 3
    max_model_len: int = 16384
    max_new_tokens: int = 512
    result_limit: int = 3000
    fewshot_k: int = 3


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
