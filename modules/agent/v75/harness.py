from __future__ import annotations

import json
import re
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field

from .data import allowed_tools, user_audio_paths
from .prompt import dump_result, history_messages, installed_apps_block, system_prompt, tool_specs
SPEECH_TOOL = "speech.verify"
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
    speech_tool: bool = False
    max_verify: int = 2
    max_review: int = 1
    gates: frozenset = frozenset()

    ask_all_required: bool = False
    keep_reasoning: bool = False
    app_block: bool = False
    rules: str = "v1"
    trace_full: bool = False
    rollout_dump: bool = False
    temporal_ir_rule: bool = False

    keep_mode: str = "all"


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
    hypo_state: dict = field(default_factory=dict)
    plan: dict | None = None
    writes: list = field(default_factory=list)
    n_review: int = 0
    evidence: str = ""
    xref_blocked: set = field(default_factory=set)
    ctx_evidence: str = ""
    app_evidence: dict = field(default_factory=dict)
    n_xref_app: int = 0
    argfix_state: dict = field(default_factory=dict)
    arg_fixes: list = field(default_factory=list)
    error: str | None = None
    level: int = 0
    llm_s: float = 0.0
    prompt_s: float = 0.0
    prompt_tokens: int = 0
    trace_rounds: list = field(default_factory=list)
    rollout: list = field(default_factory=list)


class Agent:
    def __init__(self, llm, catalog: dict[str, dict], cfg: AgentConfig, bank=None, exclude_self: bool = False,
                 verifier=None, hinter=None, plans=None, hypo=None, argfix=None):

        self.llm, self.catalog, self.cfg, self.bank, self.exclude_self = llm, catalog, cfg, bank, exclude_self
        self.verifier, self.hinter, self.plans, self.hypo, self.argfix = verifier, hinter, plans or {}, hypo, argfix


    def _render(self, ep: Episode) -> str | None:

        budget = self.cfg.max_model_len - self.cfg.max_new_tokens
        while ep.level <= 3:
            prompt = self.llm.render(*self.messages(ep, ep.level))
            ep.prompt_tokens = self.llm.count_tokens(prompt)
            if ep.prompt_tokens <= budget:
                return prompt
            ep.level += 1
        return None


    def _remember(self, ep: Episode, name: str, args: dict, result) -> None:

        app, k = name.split(".")[0], self.catalog.get(name, {}).get("kind")
        if k == "read":
            ep.seen[name + json.dumps(args, sort_keys=True, ensure_ascii=False)] = result
        elif k == "write":
            ep.seen = {key: v for key, v in ep.seen.items() if key.split(".")[0] != app}


    @staticmethod
    def _context_value_present(ep: Episode, param: str) -> bool:
        def walk(obj) -> bool:
            if isinstance(obj, dict):
                if param in obj and obj[param] not in (None, "", [], {}):
                    return True
                return any(walk(v) for v in obj.values())
            if isinstance(obj, list):
                return any(walk(x) for x in obj)
            return False
        return walk(ep.item.get("context")) or walk(ep.item.get("history"))


    def _fix_ask(self, ep: Episode, args: dict) -> dict:

        tool, ps = args.get("tool_name"), args.get("params")
        schema = (self.catalog.get(tool, {}).get("parameters") or {})
        props = schema.get("properties") or {}
        required = schema.get("required") or []
        if not props or not isinstance(ps, list):
            return args
        valid = [p for p in ps if p in props] or list(ps)
        if not self.cfg.ask_all_required:
            return {**args, "params": valid[:1]}
        keep = valid
        if required:
            req = set(required)
            keep = [p for p in keep if p in req]
        keep = [p for p in keep if not self._param_derivable(ep, tool, p)]
        if not keep:
            keep = valid[:1]
        return {**args, "params": keep}

    def _unseen_ref(self, ep: Episode, name: str, args: dict) -> str | None:

        props = (self.catalog.get(name, {}).get("parameters") or {}).get("properties") or {}
        for k, v in args.items():
            if "x-ref" not in props.get(k, {}):
                continue
            for vv in (v if isinstance(v, list) else [v]):
                if json.dumps(vv, ensure_ascii=False) not in ep.evidence:
                    return f"{k}={json.dumps(vv, ensure_ascii=False)}"
        return None

    @staticmethod
    def _add_app_evidence(ep: Episode, name: str, result) -> None:
        app = name.split(".")[0]
        ep.app_evidence[app] = ep.app_evidence.get(app, "") + json.dumps(result, ensure_ascii=False)
