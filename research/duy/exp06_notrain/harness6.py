from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

HERE = Path(__file__).resolve().parent

import lifemate as L
from tau2.data_model.message import ToolCall, ToolMessage, UserMessage
from tau2.data_model.tasks import InitialState, Task, UserScenario
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.utils.llm_utils import to_litellm_messages

ASK = L.ASK


@dataclass
class Ext:
    askgate: str = "off"
    feedback: str = "off"
    time_resolver: str = "off"
    askgate_clean: bool = False
    optdrop: str = "off"

    @property
    def any(self) -> bool:
        return (self.askgate, self.feedback, self.time_resolver, self.optdrop) != ("off",) * 4


class GatedEnvironment6(L.GatedEnvironment):


    def __init__(self, *a, ext: Ext, sample: dict, request_text: str, user_text=L.oracle_text, **kw):
        super().__init__(*a, **kw)
        self.ext, self.sample, self.request_text = ext, sample, request_text
        self.events: list[dict] = []
        self.turn = 0
        self.asked: set = set()
        self.ask_gate = self.fb = self.timer = None
        if ext.askgate != "off":
            from askgate import AskGate
            clean = {"dis_unigram": False, "dis_temporal": False} if ext.askgate_clean else {}
            self.ask_gate = AskGate(ext.askgate, self.catalog, sample.get("history") or [], request_text=request_text,
                                    **clean)
        if ext.feedback != "off":
            from feedback import Feedback
            self.fb = Feedback(self.catalog)
        if ext.time_resolver != "off":
            from timeresolve import TimeChecker
            self.timer = TimeChecker(ext.time_resolver, sample["context"], request_text, sample.get("history") or [],
                                     user_text=user_text)

    def sync_tools(self):
        self.turn = getattr(self, "turn", 0) + 1
        return super().sync_tools()

    def _block(self, message: ToolCall, why: str, content: str) -> ToolMessage:
        self.last_block = why
        self.blocked[why.split(":")[0]] += 1
        self.blocked_log.append({"name": L.real_name(message.name), "arguments": message.arguments, "why": why})
        return ToolMessage(id=message.id, role="tool", content=content, requestor=message.requestor,
                           error=True, execution_status="rejected")
