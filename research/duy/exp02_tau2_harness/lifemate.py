from __future__ import annotations

import json
import time
from collections import Counter
from typing import Any, Callable, Optional

import tau2_setup
from pydantic import ConfigDict
from tau2.agent.llm_agent import SYSTEM_PROMPT, LLMAgent
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, ToolMessage, UserMessage
from tau2.data_model.tasks import InitialState, Task, UserScenario
from tau2.environment.environment import Environment
from tau2.environment.tool import BaseTool
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.user.user_simulator import STOP, DummyUser
from tau2.utils.llm_utils import to_litellm_messages

from codemode import RUN_CODE, CodeRun, CodeTool, signatures
from fewshot import FewShotBank, format_examples
from textcalls import coerce_args, parse_text_calls
from timetable import time_table

ASK = "sys.ask_missing_info"
SEP = "__"


def model_name(name: str) -> str:
    return name.replace(".", SEP)


def real_name(name: str) -> str:
    return name.replace(SEP, ".", 1) if SEP in name else name


def canon(args: Any) -> str:
    return json.dumps(args, ensure_ascii=False, sort_keys=True)


def scalars(x: Any, out: set) -> set:

    if isinstance(x, dict):
        for v in x.values():
            scalars(v, out)
    elif isinstance(x, list):
        for v in x:
            scalars(v, out)
    elif isinstance(x, (str, int, float)) and not isinstance(x, bool):
        out.add(str(x))
    return out


class CatalogTool(BaseTool):


    model_config = ConfigDict(arbitrary_types_allowed=True)
    spec: dict
    env: Any = None

    @property
    def real(self) -> str:
        return self.spec["name"]

    @property
    def kind(self) -> str:
        return self.spec.get("kind", "")

    @property
    def props(self) -> dict:
        return (self.spec.get("parameters") or {}).get("properties") or {}

    @property
    def required(self) -> list:
        return list((self.spec.get("parameters") or {}).get("required") or [])

    @property
    def xref(self) -> list:
        return [k for k, v in self.props.items() if v.get("x-ref")]

    @property
    def one_of(self):
        return (self.spec.get("parameters") or {}).get("x-one-of")


    def _call(self, **kwargs):
        return self.env.call(self.real, kwargs)


def catalog_tools(sample: dict, catalog: dict, env) -> list[CatalogTool]:
    names = [n for app in sample["context"]["installed_apps"].values() for n in app["tools"]] + [ASK]
    return [CatalogTool(name=model_name(n), spec=catalog[n], env=env) for n in dict.fromkeys(names) if n in catalog]


def _absorb(message, state) -> None:

    if isinstance(message, MultiToolMessage):
        state.messages.extend(message.tool_messages)
    elif message is not None:
        state.messages.append(message)


def _done() -> AssistantMessage:
    return AssistantMessage(role="assistant", content="Xong.", cost=0.0)


class LifeMateAgent(LLMAgent):


    def __init__(self, tools, domain_policy: str, llm: Optional[str], llm_args: Optional[dict] = None, *,
                 instruction: str, genv: GatedEnvironment, max_rounds: int = 4, backend=None,
                 text_tools: Optional[dict] = None, stop_tools: frozenset = frozenset()):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm or "gold", llm_args=llm_args,
                         additional_stop_tool_names=stop_tools)
        self.instruction, self.genv, self.max_rounds = instruction, genv, max_rounds
        self.backend, self.text_tools = backend, text_tools
        self.rounds, self.llm_errors = 0, []

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT.format(domain_policy=self.domain_policy, agent_instruction=self.instruction)

    def _generate_next_message(self, message, state) -> AssistantMessage:
        if self.genv.stop_requested or self.rounds >= self.max_rounds:
            _absorb(message, state)
            return _done()
        self.rounds += 1
        if self.backend is not None:
            _absorb(message, state)
            return self.backend(state.system_messages + state.messages, self.tools)
        try:
            msg = super()._generate_next_message(message, state)
        except Exception as e:
            self.llm_errors.append(f"{type(e).__name__}: {e}"[:300])
            return _done()
        if self.text_tools is not None and not msg.is_tool_call() and "call>" in (msg.content or ""):
            calls, rest = parse_text_calls(msg.content)
            tcs = []
            for name, args in calls:
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = None
                if isinstance(args, dict) and name in self.text_tools:
                    args = coerce_args(self.text_tools[name].props, args)
                tcs.append(ToolCall(id=f"t{self.rounds}_{len(tcs)}", name=name,
                                    arguments=args if isinstance(args, dict) else {"__invalid__": True}))
            msg.tool_calls, msg.content = (tcs or None), (rest or None)
        if not (msg.is_tool_call() or msg.has_content()):
            msg.content = "Xong."
        return msg


class ScriptedUser(DummyUser):


    def generate_next_message(self, message, state):
        return UserMessage(role="user", content=STOP), state


def oracle_text(i, turn) -> str:

    return turn["audio_text"]


def _usage(messages: list) -> dict:

    turns = [m for m in messages if isinstance(m, AssistantMessage) and m.usage]
    prompts = [m.usage.get("prompt_tokens") or 0 for m in turns]
    finish = [((m.raw_data or {}).get("choices") or [{}])[0].get("finish_reason") for m in turns]
    return {"prompt_tokens_max": max(prompts, default=0),
            "completion_tokens": sum(m.usage.get("completion_tokens") or 0 for m in turns),
            "truncated": sum(f == "length" for f in finish)}
