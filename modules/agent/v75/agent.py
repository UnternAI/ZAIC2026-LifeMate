from __future__ import annotations

import json
import os
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from modules.agent.base import Agent

from . import prompt as _vi, prompt_en as _en
from .prompt import dump_result, history_messages, installed_apps_block, system_prompt, tool_specs
from .toolcall import parse_output

REPO_ROOT = Path(__file__).resolve().parents[3]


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
    n_verify: int = 0
    seen: dict = field(default_factory=dict)
    hint_state: dict = field(default_factory=dict)
    error: str | None = None
    level: int = 0
    prompt_tokens: int = 0
    trace_rounds: list = field(default_factory=list)


def allowed_tools(item: dict) -> list[str]:
    names = [t for app in item["context"]["installed_apps"].values() for t in app["tools"]]
    return names + ["sys.ask_missing_info"]


def user_audio_paths(item: dict) -> list[str]:

    paths = [h["audio"] for h in item.get("history", []) if h.get("role") == "user" and h.get("audio")]
    return paths + [item["audio"]]


def load_catalog_with_apps(split: str) -> dict[str, dict]:

    from common.env import data_root

    with open(data_root() / split / f"{split}_tools_catalog.json", encoding="utf-8") as f:
        cat = json.load(f)
    out = {}
    for app in cat["apps"]:
        info = {k: app[k] for k in APP_FIELDS if k in app}
        for t in app["tools"]:
            out[t["name"]] = {**t, "app_info": info}
    return out


class V75Agent(Agent):


    def __init__(self, cfg: V75Config | None = None, llm=None, transcriber=None):
        self.cfg = cfg or V75Config.from_env()
        self.llm = llm
        self.backend = None
        self.live_asr = False
        self.transcriber = transcriber
        self.asr_evidence_status = 'legacy'
        self.catalog: dict[str, dict] = {}
        self.split = None
        self.trace_full = bool(os.environ.get("V75_TRACE_FULL"))
        self.episodes: list[Episode] = []


    def setup(self, split: str) -> None:
        self.split = split
        self.catalog = load_catalog_with_apps(split)
        if self.cfg.speech_placebo:
            from .speech_placebo import SPEECH_SPEC, SPEECH_TOOL
            self.catalog[SPEECH_TOOL] = SPEECH_SPEC
        if self.llm is None:
            self.llm = self._build_llm()
        if self.transcriber is None:
            from modules.asr import transcriber_for_split

            self.transcriber = (transcriber_for_split(split, rule_safety=True)
                                if self.cfg.asr_rule_safety else transcriber_for_split(split))
            self.live_asr = True

    def _build_llm(self):
        from modules.llm.vllm_local import LocalBackend

        from .llm import BudgetForcing, TemporalIR

        self.backend = LocalBackend(
            REPO_ROOT / "weights" / "Qwen3.5-4B-v75", self.cfg.max_model_len,
            self.cfg.max_new_tokens, self.cfg.thinking, seed=int(os.environ.get("V75_SEED", "0")),
        )
        llm = self.backend
        if self.cfg.temporal_ir:
            llm = TemporalIR(llm, spoken=self.cfg.temporal_ir_spoken)
        if self.cfg.think_budget:
            llm = BudgetForcing(llm, self.cfg.think_budget, self.cfg.action_budget, loop=self.cfg.loop_detect)
        return llm


    def _render(self, ep: Episode) -> str | None:

        budget = self.cfg.max_model_len - self.cfg.max_new_tokens
        while ep.level <= 3:
            prompt = self.llm.render(*self.messages(ep, ep.level))
            ep.prompt_tokens = self.llm.count_tokens(prompt)
            if ep.prompt_tokens <= budget:
                return prompt
            ep.level += 1
        return None
