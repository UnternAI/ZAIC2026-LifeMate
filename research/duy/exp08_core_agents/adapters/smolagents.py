from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any

import core_common as cc
from core_common import build_bundle

from smolagents import FinalAnswerTool, OpenAIServerModel, Tool, ToolCallingAgent
from smolagents.memory import ActionStep, TaskStep
from smolagents.models import ChatMessageToolCall, ChatMessageToolCallFunction, MessageRole
from smolagents.memory import ToolCall as MemToolCall
from smolagents.monitoring import LogLevel, Timing
from smolagents.utils import AgentError, AgentGenerationError


class _Stop(Exception):
    ...


class CatalogSmolTool(Tool):


    skip_forward_signature_validation = True

    def __init__(self, schema: dict, bundle: cc.Bundle):
        fn = schema["function"]
        params = fn["parameters"]
        required = set(params.get("required") or [])
        self.name = fn["name"]
        self.description = fn["description"] or self.name
        self.output_type = "string"
        self.inputs = {}
        for key, prop in params["properties"].items():
            q = dict(prop)
            q.setdefault("description", "")
            if key not in required:
                q["nullable"] = True
            self.inputs[key] = q
        self._bundle = bundle
        super().__init__()

    def forward(self, *args, **kwargs):
        return self._bundle.gated_call(self.name, kwargs)


class RoundModel(OpenAIServerModel):


    def __init__(self, bundle: cc.Bundle, **kwargs):
        super().__init__(**kwargs)
        self._bundle = bundle

    def generate(self, messages, **kwargs):
        b = self._bundle
        if not b.start_round():
            raise _Stop()
        kwargs.setdefault("timeout", b.request_timeout())
        try:
            msg = super().generate(messages, **kwargs)
        except Exception:
            raise
        usage = msg.token_usage
        choice = msg.raw.choices[0] if getattr(msg.raw, "choices", None) else None
        b.record_usage(usage.input_tokens if usage else None, usage.output_tokens if usage else None,
                       getattr(choice, "finish_reason", None))
        return msg


_TC = os.environ.get("SMOL_TOOL_CHOICE", "auto")
_TOOL_CHOICE = {} if _TC == "default" else {"tool_choice": _TC}
_TEXT_DONE = os.environ.get("SMOL_TEXT_DONE", "1") != "0"


def _jsonable(x: Any) -> Any:
    try:
        return json.loads(json.dumps(x, ensure_ascii=False, default=lambda o: str(o)[:2000]))
    except Exception:
        return str(x)[:20000]
