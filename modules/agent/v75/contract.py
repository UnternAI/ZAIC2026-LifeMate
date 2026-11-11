from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from modules.agent.react import BudgetForcing, Catalog, Episode, MarkerResolver, ReactConfig, Step, ToolCall
from modules.agent.react.catalog import installed_tools

from .prompt import dump_result, history_messages, installed_apps_block, system_prompt, tool_specs
from .speech_placebo import SPEECH_SPEC, SPEECH_TOOL, placebo_result
from .toolcall import parse_output


class V75Contract:
    max_level = 3

    def __init__(self, catalog: Catalog, cfg: V75Config):
        self.catalog, self.cfg = catalog, cfg
        if cfg.speech_placebo:
            catalog.with_tool(SPEECH_SPEC)


    def allowed_tools(self, item: dict) -> list[str]:
        return installed_tools(item) + ([SPEECH_TOOL] if self.cfg.speech_placebo else [])


    def tools(self, ep: Episode, level: int) -> list[dict]:
        return tool_specs(self.catalog, ep.allowed, compact=level >= 3)

    def observation(self, result: Any) -> str:
        return dump_result(result, self.cfg.result_limit)


    def parse(self, output: str) -> Step:
        thinking = None
        if "</think>" in output and "<think>" not in output.split("</think>", 1)[0]:

            think, output = output.split("</think>", 1)
            thinking = think.strip()
        calls, content = parse_output(output, self.catalog)
        return Step(thinking, tuple(ToolCall(n, a) for n, a in calls), content)


def temporal_rewriter(spoken: bool):

    from .temporal_ir import now_from_prompt, resolve, resolve_ctx, rewrite_last

    def rewriter_for(prompt: str):
        now = now_from_prompt(prompt) if spoken else None
        solver = (lambda ex: resolve_ctx(ex, now)) if now is not None else resolve
        return lambda text: rewrite_last(text, solver)
    return rewriter_for


def decoder(backend, cfg: V75Config):

    llm = backend
    if cfg.temporal_ir:
        llm = MarkerResolver(llm, temporal_rewriter(cfg.temporal_ir_spoken))
    if cfg.think_budget:
        llm = BudgetForcing(llm, cfg.think_budget, cfg.action_budget, loop=cfg.loop_detect)
    return llm
