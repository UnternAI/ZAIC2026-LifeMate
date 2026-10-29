from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Optional

import gs_common
from lifemate import LifeMateAgent
from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import AssistantMessage, MultiToolMessage, UserMessage
from tau2.utils.llm_utils import generate

from gs_registry import Hook


@dataclass
class LLMRequest:
    messages: list
    tools: Optional[list]
    kwargs: dict
    turn: int = 0
    purpose: str = "planner"
    call_name: str = "agent_response"
    info: dict = field(default_factory=dict)

    def derive(self, purpose: str, messages: Optional[list] = None, **kwargs_update) -> "LLMRequest":
        kw = copy.deepcopy(self.kwargs)
        kw.update(kwargs_update)
        return LLMRequest(messages=list(messages if messages is not None else self.messages), tools=self.tools,
                          kwargs=kw, turn=self.turn, purpose=purpose, call_name=self.call_name)


class TurnHook(Hook):
    def before(self, agent: "GSAgent", req: LLMRequest) -> Optional[AssistantMessage]:
        return None

    def after(self, agent: "GSAgent", req: LLMRequest, msg: AssistantMessage) -> AssistantMessage:
        return msg


def finish_reason(msg: AssistantMessage) -> Optional[str]:
    return (((msg.raw_data or {}).get("choices") or [{}])[0] or {}).get("finish_reason")


class Ledger:


    def __init__(self):
        self.calls: list[dict] = []
        self.stop: Optional[str] = None

    @property
    def completion(self) -> int:
        return sum(c["completion_tokens"] for c in self.calls)

    def book(self, req: LLMRequest, msg: AssistantMessage) -> None:
        u = msg.usage or {}
        self.calls.append({"turn": req.turn, "purpose": req.purpose, "max_tokens": req.kwargs.get("max_tokens"),
                           "prompt_tokens": u.get("prompt_tokens") or 0,
                           "completion_tokens": u.get("completion_tokens") or 0,
                           "finish": finish_reason(msg), "tool_calls": len(msg.tool_calls or []), **req.info})

    def report(self) -> dict:
        return {"llm_calls": len(self.calls), "completion_tokens_all": self.completion,
                "length_finishes": sum(c["finish"] == "length" for c in self.calls),
                "recoveries": sum(c["purpose"] != "planner" for c in self.calls),
                "stop": self.stop, "calls": self.calls}


class GenSeam(LLMAgent):
    def _generate_next_message(self, message, state) -> AssistantMessage:

        if isinstance(message, UserMessage) and message.is_audio:
            raise ValueError("User message cannot be audio. Use VoiceLLMAgent instead.")
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        messages = state.system_messages + state.messages
        return self.llm_turn(messages)


class GSAgent(LifeMateAgent, GenSeam):
    def __init__(self, *a, turn_hooks: Optional[list[TurnHook]] = None, **kw):
        super().__init__(*a, **kw)
        self.turn_hooks = list(turn_hooks or [])
        self.ledger = Ledger()

    def llm_turn(self, messages: list) -> AssistantMessage:
        req = LLMRequest(messages=messages, tools=self.tools, kwargs=dict(self.llm_args), turn=self.rounds - 1)
        for h in self.turn_hooks:
            early = h.before(self, req)
            if early is not None:
                return early
        msg = self.call_llm(req)
        for h in self.turn_hooks:
            msg = h.after(self, req, msg)
        return msg

    def call_llm(self, req: LLMRequest) -> AssistantMessage:

        msg = generate(model=self.llm, tools=req.tools, messages=req.messages, call_name=req.call_name, **req.kwargs)
        self.ledger.book(req, msg)
        return msg

    def end_turn(self, reason: str) -> AssistantMessage:

        self.ledger.stop = reason
        return AssistantMessage(role="assistant", content="Xong.", cost=0.0)


def _assert_mro():
    mro = GSAgent.__mro__
    assert mro.index(LifeMateAgent) < mro.index(GenSeam) < mro.index(LLMAgent), mro


_assert_mro()
