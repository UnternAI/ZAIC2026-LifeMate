from __future__ import annotations

import os

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

import asyncio
import json
from typing import Any

import core_common as cc

from pydantic_ai import Agent, Tool
from pydantic_ai._agent_graph import ModelRequestNode
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import (ModelMessage, ModelRequest, ModelResponse, RetryFeedbackPart, RetryPromptPart,
                                  SystemPromptPart, TextPart, ThinkingPart, ToolCallPart, ToolReturnPart,
                                  UserPromptPart)


from pydantic_ai.usage import UsageLimits


def history_to_messages(history: list[dict]) -> list[ModelMessage]:

    out: list[ModelMessage] = []
    names: dict[str, str] = {}
    for m in history:
        role = m["role"]
        if role == "user":
            out.append(ModelRequest(parts=[UserPromptPart(content=m["content"])]))
        elif role == "assistant":
            parts: list[Any] = []
            if m.get("content") is not None:
                parts.append(TextPart(content=m["content"]))
            for tc in m.get("tool_calls") or []:
                fn = tc["function"]
                names[tc["id"]] = fn["name"]
                parts.append(ToolCallPart(tool_name=fn["name"], args=fn["arguments"], tool_call_id=tc["id"]))
            out.append(ModelResponse(parts=parts))
        elif role == "tool":
            part = ToolReturnPart(tool_name=names.get(m["tool_call_id"], "unknown"), content=m["content"],
                                  tool_call_id=m["tool_call_id"])
            if out and isinstance(out[-1], ModelRequest) and all(isinstance(p, ToolReturnPart) for p in out[-1].parts):
                out[-1].parts = [*out[-1].parts, part]
            else:
                out.append(ModelRequest(parts=[part]))
        else:
            raise ValueError(f"unexpected history role {role!r}")
    return out


def model_settings(b: Bundle):

    llm = b.llm

    def settings(_ctx) -> dict:
        return {"temperature": llm.temperature, "seed": llm.seed, "max_tokens": llm.max_tokens,
                "extra_body": llm.extra_body, "timeout": b.request_timeout(), "max_retries": 3}

    return settings


def _part_json(p: Any) -> dict:
    if isinstance(p, ToolCallPart):
        return {"id": p.tool_call_id, "type": "function", "function": {"name": p.tool_name, "arguments": p.args}}
    return {}


def run(sample, env, catalog, ctx) -> dict:
    return asyncio.run(_arun(sample, env, catalog, ctx))
