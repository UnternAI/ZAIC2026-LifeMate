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
    generated_tokens: int = 0
    capped: bool = False
    stop: str | None = None
    render_s: float = 0.0
    llm_s: float = 0.0
    tool_s: float = 0.0
    date_blocked: bool = False
    number_blocked: bool = False
    read_retries: int = 0
    read_rewrites: int = 0


READ_RETRY_HEADROOM = 2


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
        self.last_stats: dict | None = None
        self._decoded: int | None = None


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
        self._count_decoded(self.backend)
        llm = self.backend
        if self.cfg.temporal_ir:
            llm = TemporalIR(llm, spoken=self.cfg.temporal_ir_spoken, ext=self.cfg.temporal_ir_ext)
        if self.cfg.think_budget:
            llm = BudgetForcing(llm, self.cfg.think_budget, self.cfg.action_budget, loop=self.cfg.loop_detect)
        return llm

    def _count_decoded(self, backend) -> None:

        decode = getattr(backend, "_decode", None)
        if decode is None:
            return
        self._decoded = 0

        def counted(*args, **kwargs):
            out = decode(*args, **kwargs)
            self._decoded += len(out.token_ids)
            return out

        backend._decode = counted


    def _render(self, ep: Episode) -> str | None:

        budget = self.cfg.max_model_len - self.cfg.max_new_tokens
        while ep.level <= 3:
            prompt = self.llm.render(*self.messages(ep, ep.level))
            ep.prompt_tokens = self.llm.count_tokens(prompt)
            if ep.prompt_tokens <= budget:
                return prompt
            ep.level += 1
        return None


    def _tool_evidence(self, ep: Episode) -> str:

        past = [json.dumps(r, ensure_ascii=False) for h in ep.item.get("history", []) if h.get("role") != "user"
                for r in h.get("tool_results") or []]
        return "\n".join(past + [m["content"] for m in ep.messages if m["role"] == "tool"])

    def _now(self, ep: Episode):

        from .prompt import system_prompt
        from .temporal_ir import now_from_prompt
        return now_from_prompt(system_prompt(ep.item, "", "", self.cfg.rules))

    def _can_resend(self, ep: Episode) -> bool:

        cap = self.cfg.sample_token_cap
        return ep.rounds < self.cfg.max_rounds and not (cap and ep.generated_tokens > cap + self.cfg.action_budget)

    def _blocked_write(self, ep: Episode, name: str, args: dict) -> dict | None:

        cfg = self.cfg
        check_date = cfg.date_check and not ep.date_blocked
        check_number = cfg.number_check and not ep.number_blocked
        spec = self.catalog.get(name, {})
        if not (check_date or check_number) or spec.get("kind") != "write" or not self._can_resend(ep):
            return None
        from .support import conflict_message, date_conflicts, number_conflicts, number_message
        evidence = self._tool_evidence(ep)
        if check_date:
            conf = date_conflicts(ep.query, self._now(ep), spec, args, evidence=evidence)
            if conf:
                ep.date_blocked = True
                return {"ok": False, "error": conflict_message(conf)}
        if check_number:
            conf = number_conflicts(ep.query, spec, args, evidence=evidence)
            if conf:
                ep.number_blocked = True
                return {"ok": False, "error": number_message(conf)}
        return None

    def _retry_read(self, ep: Episode, name: str, args: dict, result, call: dict):

        from .support import is_empty_result, relaxed_queries
        if not is_empty_result(result):
            return result
        for cand in relaxed_queries(self.catalog.get(name, {}), args, ep.query):
            if ep.n_calls + 1 > self.cfg.max_calls - READ_RETRY_HEADROOM:
                break
            key = name + json.dumps(cand, sort_keys=True, ensure_ascii=False)
            if key in ep.seen or not ep.env.validate(name, cand)["ok"]:
                continue
            got = ep.env.call(name, cand)
            ep.n_calls += 1
            ep.read_retries += 1
            failed = isinstance(got, dict) and (got.get("ok") is False or bool(got.get("error")))
            if not failed and not is_empty_result(got):
                ep.seen[key] = got
                ep.read_rewrites += 1
                call["arguments"] = cand
                return got
        return result


    def _think_for(self, ep: Episode) -> int | None:

        cap = self.cfg.sample_token_cap
        if not cap or ep.generated_tokens < cap or not (self.cfg.thinking and self.cfg.think_budget):
            return None
        ep.capped = True
        return max(1, min(self.cfg.capped_think, self.cfg.think_budget))

    def _generate(self, prompts: list[str], batch: list[Episode], think: int | None) -> list[str]:

        n0, t = self._decoded, time.perf_counter()
        if think is None or not hasattr(self.llm, "think_budget"):
            outs = self.llm.generate(prompts, batch)
        else:
            default, self.llm.think_budget = self.llm.think_budget, think
            try:
                outs = self.llm.generate(prompts, batch)
            finally:
                self.llm.think_budget = default
        dt = time.perf_counter() - t
        engine = self._decoded is not None and len(batch) == 1
        for ep, out in zip(batch, outs):
            ep.llm_s += dt
            ep.generated_tokens += (self._decoded - n0) if engine else self.llm.count_tokens(out)
        return outs
