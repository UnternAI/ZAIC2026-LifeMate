from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict
    requestor: str = "assistant"


@dataclass
class SystemMessage:
    content: str
    role: str = "system"


@dataclass
class UserMessage:
    content: str
    role: str = "user"


@dataclass
class AssistantMessage:
    content: Optional[str] = None
    tool_calls: Optional[list[ToolCall]] = None
    role: str = "assistant"
    raw: Any = None
    generation_time_seconds: float = 0.0

    def is_tool_call(self) -> bool:
        return bool(self.tool_calls)

    def validate(self) -> None:
        if not self.content and not self.tool_calls:
            self.content = ""


@dataclass
class ToolMessage:
    id: str
    content: str
    requestor: str = "assistant"
    error: bool = False
    role: str = "tool"
    note: Optional[str] = None


@dataclass
class MultiToolMessage:
    tool_messages: list[ToolMessage]
    role: str = "tool"


Message = Any


class BaseTool:
    name: str

    @property
    def openai_schema(self) -> dict:
        raise NotImplementedError

    def __call__(self, arguments: dict) -> Any:
        raise NotImplementedError


class Environment:


    def __init__(self, tools: list[BaseTool]):
        self.tools = {t.name: t for t in tools}

    def make_tool_call(self, name: str, arguments: dict) -> Any:

        if name not in self.tools:
            raise ValueError(f"Tool '{name}' not found.")
        return self.tools[name](arguments)

    @staticmethod
    def to_json_str(resp: Any) -> str:
        return resp if isinstance(resp, str) else json.dumps(resp, ensure_ascii=False, default=str)

    def get_response(self, message: ToolCall) -> ToolMessage:
        error = False
        try:
            resp = self.make_tool_call(message.name, message.arguments)
        except Exception as e:
            resp, error = f"Error: {e}", True
        return ToolMessage(id=message.id, content=self.to_json_str(resp), requestor=message.requestor, error=error)


@dataclass
class LLMAgentState:
    system_messages: list[SystemMessage]
    messages: list[Message]


Generate = Callable[[list[Message], list[BaseTool]], AssistantMessage]


class LLMAgent:
    agent_instruction = AGENT_INSTRUCTION

    def __init__(self, tools: list[BaseTool], domain_policy: str, generate: Generate,
                 additional_stop_tool_names: frozenset[str] = frozenset()):
        self.tools, self.domain_policy, self.generate = tools, domain_policy, generate
        self.additional_stop_tool_names = additional_stop_tool_names

    def is_stop(self, message: AssistantMessage) -> bool:
        return any(c.name in self.additional_stop_tool_names for c in message.tool_calls or [])

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT.format(domain_policy=self.domain_policy, agent_instruction=self.agent_instruction)

    def get_init_state(self, message_history: Optional[list[Message]] = None) -> LLMAgentState:
        return LLMAgentState(system_messages=[SystemMessage(self.system_prompt)], messages=list(message_history or []))

    def generate_next_message(self, message: Message, state: LLMAgentState) -> tuple[AssistantMessage, LLMAgentState]:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        assistant_message = self.generate(state.system_messages + state.messages, self.tools)
        state.messages.append(assistant_message)
        return assistant_message, state


class TerminationReason(str, Enum):
    AGENT_STOP = "agent_stop"
    STOP_TOOL = "stop_tool"
    MAX_STEPS = "max_steps"
    TOO_MANY_ERRORS = "too_many_errors"
    TIMEOUT = "timeout"


class Orchestrator:


    def __init__(self, agent: LLMAgent, environment: Environment, message_history: list[Message],
                 first_message: UserMessage, max_steps: int = 4, max_errors: int = 10, deadline_s: float = 25.0,
                 tau2_stop_rule: bool = False):
        self.agent, self.environment = agent, environment
        self.tau2_stop_rule = tau2_stop_rule
        self.max_steps, self.max_errors, self.deadline_s = max_steps, max_errors, deadline_s
        self.agent_state = agent.get_init_state(message_history)
        self.message_history = list(message_history)
        self.message: Message = first_message
        self.trajectory: list[Message] = [first_message]
        self.step_count = self.num_errors = 0
        self.done, self.termination_reason = False, None

    def _execute_tool_calls(self, tool_calls: list[ToolCall]) -> list[ToolMessage]:
        results = []
        for tc in tool_calls:
            r = self.environment.get_response(tc)
            self.num_errors += r.error
            results.append(r)
        return results

    @staticmethod
    def _wrap_tool_results(results: list[ToolMessage]) -> Message:
        return MultiToolMessage(results) if len(results) > 1 else results[0]


    def _check_termination(self) -> None:
        if self.step_count >= self.max_steps:
            self.done, self.termination_reason = True, TerminationReason.MAX_STEPS
        elif self.num_errors >= self.max_errors:
            self.done, self.termination_reason = True, TerminationReason.TOO_MANY_ERRORS
        elif time.perf_counter() - self._t0 > self.deadline_s:
            self.done, self.termination_reason = True, TerminationReason.TIMEOUT

    def get_messages(self) -> list[Message]:

        return self.agent_state.system_messages + self.message_history + self.trajectory

    def run(self) -> TerminationReason:
        self._t0 = time.perf_counter()
        while not self.done:
            self.step()
        return self.termination_reason
