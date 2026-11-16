from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from datetime import date, datetime
from typing import Any, Callable
from zoneinfo import ZoneInfo

from modules.agent.react import BudgetForcing, Catalog, Episode, MarkerResolver, ReactConfig, Step, ToolCall
from modules.agent.react.catalog import installed_tools

from .env import get_env
from .prompt import RULES_BY_NAME, dump_result, history_messages, installed_apps_block, tool_specs
from .speech_placebo import SPEECH_SPEC, SPEECH_TOOL, placebo_result
from .timeutil import time_table
from .toolcall import parse_output


def _now(ctx: dict) -> datetime:
    now = datetime.fromisoformat(ctx["current_time"])
    if ctx.get("timezone"):
        tz = ZoneInfo(ctx["timezone"])
        now = now.replace(tzinfo=tz) if now.tzinfo is None else now.astimezone(tz)
    if now.utcoffset() is None:
        raise ValueError("context must supply an offset-aware current_time or a valid timezone")
    return now


def _rules(item: dict, cfg: "V9Config", apps: str) -> str:
    return RULES_BY_NAME[cfg.rules]


def _apps(item: dict, cfg: "V9Config", apps: str) -> str:
    return apps


def render_system(item: dict, cfg: "V9Config", apps: str = "") -> str:
    unknown = [n for n in cfg.sections if n not in SECTIONS]
    if unknown:
        raise ValueError(f"unknown prompt sections {unknown}; known: {', '.join(SECTIONS)}")
    return "\n\n".join(t for t in (SECTIONS[n](item, cfg, apps) for n in cfg.sections) if t)


class AgentContract:
    max_level = 3

    def __init__(self, catalog: Catalog, cfg: V9Config):


        if cfg.rules not in RULES_BY_NAME:
            raise ValueError(f"unknown rules {cfg.rules!r}; known: {', '.join(RULES_BY_NAME)}")
        unknown = [n for n in cfg.sections if n not in SECTIONS]
        if unknown:
            raise ValueError(f"unknown prompt sections {unknown}; known: {', '.join(SECTIONS)}")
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


def temporal_rewriter(spoken: bool, ext: bool = False, fix: bool = False, more: bool = False):

    from .temporal_ir import now_from_prompt, resolve, resolve_ctx, rewrite_last

    def rewriter_for(prompt: str):
        now = now_from_prompt(prompt) if spoken else None
        if now is None:
            return lambda text: rewrite_last(text, resolve)
        if not fix and not more:
            return lambda text: rewrite_last(text, lambda ex: resolve_ctx(ex, now, ext=ext))
        ref_dates: list = []

        def solver(ex: str):
            res = resolve_ctx(ex, now, ext=ext, fix=fix, ref_dates=ref_dates, more=more)
            m = re.match(r"(\d{4})-(\d{2})-(\d{2})T", res or "")
            if m:
                ref_dates.append(date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
            return res
        return lambda text: rewrite_last(text, solver)
    return rewriter_for


def decoder(backend, cfg: V9Config):

    llm = backend
    if cfg.temporal_ir:
        llm = MarkerResolver(llm, temporal_rewriter(cfg.temporal_ir_spoken, cfg.temporal_ir_ext,
                                                    getattr(cfg, "temporal_ir_fix", True),
                                                    getattr(cfg, "temporal_ir_more", False)))
    if cfg.think_budget:
        llm = BudgetForcing(llm, cfg.think_budget, cfg.action_budget, loop=cfg.loop_detect)
    return llm


V75Config = V9Config
V75_SECTIONS = V9_SECTIONS


V75Contract = AgentContract
