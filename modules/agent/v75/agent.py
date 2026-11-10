from __future__ import annotations

import json
import os
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from modules.agent.base import Agent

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


def load_asr_cache(paths: str) -> dict:

    out = {}
    for p in (s.strip() for s in paths.split(",") if s.strip()):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if "user_speech" in r:
                        out[(str(r["id"]), r["audio"])] = r["user_speech"]
                    else:
                        out[r["audio"]] = r["text"]
    return out


def cache_lookup(cache: dict, sample: dict) -> dict[str, str]:
    sid = str(sample["id"])
    out = {}
    for p in user_audio_paths(sample):
        v = cache.get((sid, p), cache.get(p))
        if v is not None:
            out[p] = v
    return out


class V75Agent(Agent):


    def __init__(self, cfg: V75Config | None = None, llm=None, transcriber=None):
        self.cfg = cfg or V75Config.from_env()
        self.llm = llm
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
            self.transcriber = self._default_transcriber(split)


    def run(self, sample: dict, env) -> None:
        t0 = time.perf_counter()
        ep = self.start(sample, env, self.texts_for(sample))
        if self.trace_full:
            self.episodes.append(ep)
        while not ep.done:
            if self.cfg.deadline_s and time.perf_counter() - t0 > self.cfg.deadline_s:
                ep.error, ep.done = "deadline", True
                break
            self.round([ep])


    def _render(self, ep: Episode) -> str | None:

        budget = self.cfg.max_model_len - self.cfg.max_new_tokens
        while ep.level <= 3:
            prompt = self.llm.render(*self.messages(ep, ep.level))
            ep.prompt_tokens = self.llm.count_tokens(prompt)
            if ep.prompt_tokens <= budget:
                return prompt
            ep.level += 1
        return None
