from __future__ import annotations

import logging
import os
import tempfile
from typing import Any

import core_common
from core_common import Bundle, build_bundle


os.environ.setdefault("QWEN_AGENT_DEFAULT_WORKSPACE", os.path.join(tempfile.gettempdir(), "qwen_agent_exp08_workspace"))

import qwen_agent.agents.fncall_agent as _fncall_mod
from qwen_agent.agents import FnCallAgent
from qwen_agent.llm import get_chat_model
from qwen_agent.llm.base import ModelServiceError
from qwen_agent.llm.schema import ASSISTANT, FUNCTION, USER, FunctionCall, Message
from qwen_agent.log import logger as _qa_logger
from qwen_agent.tools.base import BaseTool
from qwen_agent.utils.utils import json_loads

_qa_logger.setLevel(logging.WARNING)


class _Stop(Exception):
    ...


def _lenient_args(params: Any) -> Any:

    if isinstance(params, str):
        try:
            return json_loads(params) if params.strip() else {}
        except ValueError:
            return params
    return params


class LifeMateTool(BaseTool):


    def call(self, params, **kwargs) -> str:
        return self.bundle.gated_call(self.name, _lenient_args(params))


class LifeMateAgent(FnCallAgent):


    def __init__(self, bundle: Bundle, **kwargs):
        self.bundle = bundle
        super().__init__(**kwargs)

    def _call_llm(self, messages, functions=None, stream=True, extra_generate_cfg=None):
        if not self.bundle.start_round():
            raise _Stop()
        cfg = dict(extra_generate_cfg or {})
        cfg["request_timeout"] = self.bundle.request_timeout()
        return super()._call_llm(messages, functions=functions, stream=stream, extra_generate_cfg=cfg)


def _tap(stream, bundle: Bundle, raw: bool):

    usage, finish = None, None
    try:
        for chunk in stream:
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage
            if chunk.choices:
                ch = chunk.choices[0]
                finish = ch.finish_reason or finish
                if raw and ch.delta is not None:
                    for tc in getattr(ch.delta, "tool_calls", None) or []:
                        if tc.function is not None and tc.function.arguments is None:
                            tc.function.arguments = ""
            yield chunk
    finally:
        bundle.record_usage(getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None), finish)


def _instrument(llm, bundle: Bundle, raw: bool) -> None:
    create = llm._chat_complete_create

    def metered(*args, **kwargs):
        if kwargs.get("stream"):
            kwargs["stream_options"] = {"include_usage": True}
        out = create(*args, **kwargs)
        return _tap(out, bundle, raw) if kwargs.get("stream") else out

    llm._chat_complete_create = metered


def _qwen_messages(bundle: Bundle) -> list[Message]:

    out, names = [], {}
    for m in bundle.history:
        role = m["role"]
        if role == "user":
            out.append(Message(role=USER, content=m.get("content") or ""))
        elif role == "assistant":
            if m.get("content"):
                out.append(Message(role=ASSISTANT, content=m["content"]))
            for tc in m.get("tool_calls") or []:
                names[tc["id"]] = tc["function"]["name"]
                out.append(Message(role=ASSISTANT, content="", extra={"function_id": tc["id"]},
                                   function_call=FunctionCall(name=tc["function"]["name"],
                                                              arguments=tc["function"]["arguments"])))
        elif role == "tool":
            out.append(Message(role=FUNCTION, name=names.get(m["tool_call_id"], ""), content=m.get("content") or "",
                               extra={"function_id": m["tool_call_id"]}))
        else:
            raise ValueError(f"unexpected history role {role!r}")
    out.append(Message(role=USER, content=bundle.request["content"]))
    return out


def run(sample, env, catalog, ctx):
    b = build_bundle(sample, env, catalog, ctx)
    _fncall_mod.MAX_LLM_CALL_PER_RUN = ctx.max_rounds
    agent = build_agent(b)
    request = _qwen_messages(b)
    resp: list[Message] = []
    error = None
    try:
        for resp in agent.run(request, seed=ctx.llm.seed):
            pass
    except _Stop:
        pass
    except ModelServiceError as e:
        if b.expired():
            b.record_error(e)
            b._stop_reason = "timeout"
        else:
            error = f"ModelServiceError: {e}"[:300]
    if error is None and resp and resp[-1].role == FUNCTION:

        b.start_round() if (b.rounds >= b.ctx.max_rounds or b.genv.stop_requested) else None
    msgs = [*b.messages(), *[m.model_dump() for m in resp]]
    return b.info(error=error, messages=msgs, fncall_mode=MODE,
                  reasoning_dropped=not any(getattr(m, "reasoning_content", None) for m in resp))
