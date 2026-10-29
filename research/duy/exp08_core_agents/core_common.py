from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _main_repo() -> Path:

    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                             capture_output=True, text=True, check=True).stdout.strip()
        return Path(out).parent
    except Exception:
        return REPO


MAIN_REPO = _main_repo()


for p in (str(EXP02), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

import tau2_setup
from fewshot import FewShotBank, format_examples
from lifemate import (ASK, LIFEMATE_INSTRUCTION, LIFEMATE_INSTRUCTION_V2, LIFEMATE_POLICY, LIFEMATE_POLICY_V2,
                      CatalogTool, GatedEnvironment, catalog_tools, history_messages, model_name, oracle_text)
from tau2.agent.llm_agent import SYSTEM_PROMPT
from tau2.data_model.message import ToolCall
from tau2.utils.llm_utils import to_litellm_messages
from timetable import time_table


@dataclass
class RunCtx:

    llm: LLMConfig
    bank: Optional[FewShotBank] = None
    request_text: str = ""
    prompt: str = "v2"
    date_table: bool = True
    fewshot_k: int = 3
    max_rounds: int = 4
    deadline_s: float = 300.0
    checks: tuple = GatedEnvironment.CHECKS


def _parse_args(args: Any) -> dict:

    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            return {"__invalid__": True}
    return args if isinstance(args, dict) else {"__invalid__": True}


@dataclass
class Bundle:
    sample: dict
    env: Any
    tools: list[CatalogTool]
    genv: GatedEnvironment
    system_prompt: str
    history: list[dict]
    request: dict
    openai_tools: list[dict]
    ctx: RunCtx
    t0: float = field(default_factory=time.monotonic)
    rounds: int = 0
    prompt_tokens_max: int = 0
    completion_tokens: int = 0
    truncated: int = 0
    llm_errors: list = field(default_factory=list)
    calls_log: list = field(default_factory=list)
    last_error: bool = False
    _stop_reason: Optional[str] = None
    _lock: threading.Lock = field(default_factory=threading.Lock)


    @property
    def llm(self) -> LLMConfig:
        return self.ctx.llm

    @property
    def tool_names(self) -> list[str]:
        return [t.name for t in self.tools]


    def elapsed(self) -> float:
        return time.monotonic() - self.t0

    def remaining(self) -> float:
        return self.ctx.deadline_s - self.elapsed()

    def expired(self) -> bool:
        return self.remaining() <= 0

    def request_timeout(self) -> float:

        return max(1.0, min(self.llm.request_timeout, self.remaining()))

    def start_round(self) -> bool:

        if self.genv.stop_requested:
            self._stop_reason = self._stop_reason or "ask"
            return False
        if self.rounds >= self.ctx.max_rounds:
            self._stop_reason = self._stop_reason or "max_steps"
            return False
        if self.expired():
            self._stop_reason = "timeout"
            return False
        self.rounds += 1
        return True

    def record_usage(self, prompt_tokens: Optional[int], completion_tokens: Optional[int],
                     finish_reason: Optional[str] = None) -> None:
        self.prompt_tokens_max = max(self.prompt_tokens_max, prompt_tokens or 0)
        self.completion_tokens += completion_tokens or 0
        self.truncated += finish_reason == "length"

    def record_error(self, exc: BaseException) -> None:
        self.llm_errors.append(f"{type(exc).__name__}: {exc}"[:300])


    def termination(self, error: Optional[str] = None) -> str:

        if error:
            return "agent_error"
        if self._stop_reason in ("max_steps", "timeout"):
            return self._stop_reason
        return "timeout" if self.expired() else "user_stop"
