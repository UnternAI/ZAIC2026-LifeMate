from __future__ import annotations

import json
import time
from collections import Counter
from typing import Any, Callable, Optional

from codemode import RUN_CODE, CodeRun, CodeTool, signatures
from fewshot import FewShotBank, format_examples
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


    def __init__(self, spec: dict, env):
        self.spec, self.env = spec, env
        self.real = spec["name"]
        self.name = model_name(self.real)
        self.kind = spec.get("kind", "")
        params = spec.get("parameters") or {}
        self.props = params.get("properties") or {}
        self.required = list(params.get("required") or [])
        self.xref = [k for k, v in self.props.items() if v.get("x-ref")]
        self.one_of = params.get("x-one-of")


    def __call__(self, arguments: dict):
        return self.env.call(self.real, arguments)


def catalog_tools(sample: dict, catalog: dict, env) -> list[CatalogTool]:
    names = [n for app in sample["context"]["installed_apps"].values() for n in app["tools"]] + [ASK]
    return [CatalogTool(catalog[n], env) for n in dict.fromkeys(names) if n in catalog]


class LifeMateAgent(LLMAgent):
    agent_instruction = LIFEMATE_INSTRUCTION

    def __init__(self, *args, agent_instruction: Optional[str] = None, **kwargs):
        super().__init__(*args, **kwargs)
        if agent_instruction:
            self.agent_instruction = agent_instruction

    def is_stop(self, message: AssistantMessage) -> bool:
        return not message.is_tool_call() or super().is_stop(message)


def history_messages(history: list[dict], user_text: Callable[[int, dict], str]) -> list:

    out = []
    for i, turn in enumerate(history):
        if turn["role"] == "user":
            out.append(UserMessage(user_text(i, turn)))
            continue
        calls = turn.get("tool_calls") or []
        if calls:
            tcs = [ToolCall(id=f"h{i}_{j}", name=model_name(c["name"]), arguments=c.get("arguments") or {})
                   for j, c in enumerate(calls)]
            out.append(AssistantMessage(content="", tool_calls=tcs))
            out += [ToolMessage(id=tc.id, content=json.dumps(r, ensure_ascii=False))
                    for tc, r in zip(tcs, turn.get("tool_results") or [])]
        if turn.get("text"):
            out.append(AssistantMessage(content=turn["text"]))
    return out


def oracle_text(i, turn) -> str:

    return turn["audio_text"]


def _usage(trajectory: list) -> dict:

    us = [(m.raw or {}) for m in trajectory if isinstance(m, AssistantMessage) and isinstance(m.raw, dict)]
    prompts = [u.get("usage", {}).get("prompt_tokens") or 0 for u in us]
    return {"prompt_tokens_max": max(prompts, default=0),
            "completion_tokens": sum(u.get("usage", {}).get("completion_tokens") or 0 for u in us),
            "truncated": sum(u.get("finish_reason") == "length" for u in us)}


def coerce_args(props: dict, args: dict) -> dict:

    out = {}
    for k, v in args.items():
        t = (props.get(k) or {}).get("type")
        if t == "string" and isinstance(v, (int, float)) and not isinstance(v, bool):
            v = str(v)
        elif t in ("integer", "number") and isinstance(v, str):
            try:
                v = int(v) if t == "integer" else float(v)
            except ValueError:
                pass
        out[k] = v
    return out
