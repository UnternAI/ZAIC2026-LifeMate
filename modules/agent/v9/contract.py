"""The v7.5 contract: exactly what `sft_v75.jsonl` was rendered with and what LB 78.19 ran.

Changing any output here (prompt text, tool list, message layout, result encoding, output syntax) changes the model's
input distribution and needs matching SFT data. The engine (modules.agent.react) is free to change around it.
"""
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

VERIFY_EXHAUSTED = "Đã dùng hết lượt speech.verify; tiếp tục với transcript hiện có."
V9_SECTIONS = ("rules", "user_context", "apps", "time_table")


@dataclass
class V9Config(ReactConfig):
    """Defaults = the LB 78.19 run: `--rules v2us --app-block --thinking --think-budget 1024 --action-budget 512
    --keep-reasoning --temporal-ir --temporal-ir-spoken --asr-post lam,kem,email,variants --loop-detect 12,4,512
    --fewshot-k 0 --max-rounds 8 --max-calls 10` with the speech.verify placebo."""
    rules: str = "v2us"
    app_block: bool = True
    keep_reasoning: bool = True
    temporal_ir: bool = True
    temporal_ir_spoken: bool = True
    temporal_ir_ext: bool = False
    temporal_ir_fix: bool = False
    temporal_ir_more: bool = False
    date_check: bool = False
    number_check: bool = False
    read_retry: bool = False
    asr_post: tuple = ("lam", "kem", "email", "variants")
    asr_rule_safety: bool = False
    speech_placebo: bool = True
    max_verify: int = 2
    result_limit: int = 3000
    sections: tuple = V9_SECTIONS
    model_path: str = "weights/Qwen3.5-4B-v75"
    speech_format: str | None = None

    @classmethod
    def preset(cls, name: str = "with_speech_verify", **overrides) -> "V9Config":
        """A named prompt + harness setting. A checkpoint must run with the preset its SFT rows were rendered with."""
        if name not in PRESETS:
            raise ValueError(f"unknown preset {name!r}; known: {', '.join(PRESETS)}")
        return replace(cls(), **{**PRESETS[name], **overrides})

    @classmethod
    def from_env(cls, *, default_preset: str = "with_speech_verify") -> "V9Config":
        from modules.asr.rule_safety import enabled_from_env

        e = get_env
        c = cls.preset(e("V9_PRESET", default_preset))
        c.rules = e("V9_RULES", c.rules)
        c.speech_format = os.environ.get("ASR_SPEECH_FORMAT") or c.speech_format
        if e("V9_SECTIONS"):
            c.sections = tuple(x.strip() for x in e("V9_SECTIONS").split(",") if x.strip())
        c.asr_rule_safety = enabled_from_env()
        if e("V9_ASR_POST") is not None:
            v = e("V9_ASR_POST", "")
            c.asr_post = () if v in ("", "off") else tuple(s.strip() for s in v.split(",") if s.strip())

        if e("V9_SPEECH_PLACEBO") is not None:
            c.speech_placebo = e("V9_SPEECH_PLACEBO") not in ("0", "off", "false")
        for name in ("temporal_ir_ext", "temporal_ir_fix", "temporal_ir_more", "date_check", "number_check", "read_retry"):
            if e("V9_" + name.upper()) is not None:
                setattr(c, name, e("V9_" + name.upper()) not in ("", "0", "off", "false"))
        c.apply_env("V9_")
        return c


PRESETS: dict[str, dict] = {
    "with_speech_verify": {},
    "without_speech_verify": {"speech_placebo": False},
    "v75": {},
    "v8": {"speech_placebo": False},
    "aod2": {"rules": "v2us_en2_aod2", "speech_placebo": False, "asr_post": (),
             "asr_rule_safety": False, "temporal_ir_ext": True,
             "speech_format": "agree_or_dual_v1", "model_path": "weights/Qwen3.5-4B-AOD2"},
}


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


def _user_context(item: dict, cfg: "V9Config", apps: str) -> str:
    ctx = item["context"]
    prof, loc = ctx.get("user_profile", {}), ctx.get("location") or {}
    return ("NGỮ CẢNH NGƯỜI DÙNG\n"
            f"- Tên: {prof.get('name', '')}; thành phố hiện tại: {prof.get('city', '')}\n"
            f"- Nhà: {prof.get('home_address', '')}\n- Nơi làm việc: {prof.get('work_address', '')}\n"
            f"- Vị trí hiện tại: lat {loc.get('lat')}, lng {loc.get('lng')}; múi giờ {ctx.get('timezone')}")


def _apps(item: dict, cfg: "V9Config", apps: str) -> str:
    return apps


def _time_table(item: dict, cfg: "V9Config", apps: str) -> str:
    now = _now(item["context"])
    offset = now.strftime("%z")
    return "BẢNG THỜI GIAN\n" + time_table(now.isoformat()).replace("+07:00", offset[:3] + ":" + offset[3:])


SECTIONS: dict[str, Callable[[dict, "V9Config", str], str]] = {
    "rules": _rules, "user_context": _user_context, "apps": _apps, "time_table": _time_table,
}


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

    def internal_tools(self):
        return {SPEECH_TOOL: self._speech_verify} if self.cfg.speech_placebo else {}

    def _speech_verify(self, ep: Episode, args: dict) -> dict:
        if ep.internal_calls[SPEECH_TOOL] > self.cfg.max_verify:
            return {"ok": False, "error": VERIFY_EXHAUSTED}
        return placebo_result(ep.texts[ep.item["audio"]], args.get("candidates"), args.get("fixes"))


    def messages(self, ep: Episode, level: int) -> list[dict]:
        limit = self.cfg.result_limit if level < 2 else 600
        apps = installed_apps_block(self.catalog, ep.allowed) if self.cfg.app_block else ""
        msgs = [{"role": "system", "content": render_system(ep.item, self.cfg, apps)}]
        msgs += history_messages(ep.item, ep.texts, limit)
        msgs += [m if m["role"] != "tool" or level < 2 else {**m, "content": m["content"][:limit]} for m in ep.messages]
        return msgs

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

    def assistant_message(self, step: Step) -> dict:
        msg = {"role": "assistant", "content": step.content}
        if self.cfg.keep_reasoning and step.thinking is not None:
            msg["reasoning_content"] = step.thinking
        if step.calls:
            msg["tool_calls"] = [{"type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                                 for c in step.calls]
        return msg


def temporal_rewriter(spoken: bool, ext: bool = False, fix: bool = False, more: bool = False):
    """rewriter_for(prompt) for MarkerResolver: resolve the last ⟦…⟧ against the prompt's "now" (spoken anchors).
    ``fix`` (V9_TEMPORAL_IR_FIX, default off): calendar rules of temporal_ir.fix_expr; "hôm đó" may reuse only a date this
    resolver itself returned during the same generation call (one list per call: no state across samples or rounds)."""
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
    """BudgetForcing(MarkerResolver(backend)) as configured."""
    llm = backend
    if cfg.temporal_ir:
        llm = MarkerResolver(llm, temporal_rewriter(cfg.temporal_ir_spoken, cfg.temporal_ir_ext,
                                                    getattr(cfg, "temporal_ir_fix", False),
                                                    getattr(cfg, "temporal_ir_more", False)))
    if cfg.think_budget:
        llm = BudgetForcing(llm, cfg.think_budget, cfg.action_budget, loop=cfg.loop_detect)
    return llm


V75Config = V9Config
V75_SECTIONS = V9_SECTIONS


V75Contract = AgentContract
