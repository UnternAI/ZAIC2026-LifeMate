from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING

from modules.datagen.runtime.episode.adapter import HarnessAgent
from modules.datagen.runtime.episode.adapter import RenderSpec
from modules.datagen.runtime.episode.adapter import tool_map_from_catalog
from modules.datagen.runtime.providers.base import replay_assistant
from modules.datagen.contracts.episodes.work import PublicSession
from modules.datagen.contracts.episodes.work import RoundCapture
from modules.datagen.contracts.episodes.work import Turn

if TYPE_CHECKING:
    from modules.datagen.runtime.providers.codec import ToolNameCodec


def _wire_call(call_id: str, name: str, arguments: dict, codec: ToolNameCodec) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": codec.to_wire(name),
            "arguments": json.dumps(arguments, ensure_ascii=False),
        },
    }


def _current_user(messages: list[dict]) -> int:

    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "user":
            return i
    raise ValueError("capture has no user message")


def _wire_history(
    messages: list[dict], codec: ToolNameCodec, *, replay: bool
) -> list[dict]:

    out, pending, n = [], [], 0
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                calls.append(
                    _wire_call(
                        f"h{n}",
                        tc["function"]["name"],
                        tc["function"]["arguments"],
                        codec,
                    )
                )
                n += 1
            pending = [c["id"] for c in calls]
            out.append(
                {
                    "role": "assistant",
                    "content": m.get("content") or "",
                    "tool_calls": calls,
                }
            )
        elif m["role"] == "tool":
            if not pending:
                raise ValueError("history tool result without a preceding tool call")
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": pending.pop(0),
                    "content": m["content"],
                }
            )
        else:
            out.append({"role": m["role"], "content": m["content"]})
        if replay and out[-1]["role"] == "assistant":
            out[-1]["reasoning_content"] = ""
    return out


def _turn_message(turn: Turn, codec: ToolNameCodec) -> dict:

    if turn.raw_message is not None:
        return replay_assistant(turn.raw_message)
    msg = {"role": "assistant", "content": "", "reasoning_content": turn.note or ""}
    if turn.call is not None:
        msg["tool_calls"] = [
            _wire_call(
                f"s{turn.round}", turn.call["name"], turn.call["arguments"], codec
            )
        ]
    return msg


def solver_system(system: str, rules: str) -> str:

    from modules.agent.v9.prompt import RULES_V2_EN2
    from modules.agent.v9.prompt import RULES_V2_EN2_ONECALL_V1
    from modules.agent.v9.prompt import RULES_V2US_EN2
    from modules.agent.v9.prompt import RULES_V2US_EN2_AOD2
    from modules.agent.v9.prompt import english_system

    onecall = rules == "en2_text_onecall_v1"
    rendered_onecall = system.startswith(RULES_V2_EN2_ONECALL_V1)
    if onecall or rendered_onecall:
        if not (onecall and rendered_onecall):
            raise ValueError("text onecall solver and rendered student rules must match exactly")
        return system
    aod = rules == "en2_aod2"
    if system.startswith(RULES_V2US_EN2_AOD2):
        if not aod:
            raise ValueError("the student view carries agree_or_dual rules but the solver rules are not en2_aod2")
        return system
    if not (system.startswith(RULES_V2US_EN2) or system.startswith(RULES_V2_EN2)):
        system = english_system(system, "en2" if aod else rules)
    if aod and system.startswith(RULES_V2US_EN2):
        system = RULES_V2US_EN2_AOD2 + system[len(RULES_V2US_EN2) :]
    return system


def teacher_messages(
    capture: RoundCapture,
    prior: Sequence[Turn],
    codec: ToolNameCodec,
    suffix: str,
    *,
    system_rules: str | None = None,
    replay_notes: bool = True,
) -> list[dict]:

    msgs = capture.messages
    if not msgs or msgs[0]["role"] != "system":
        raise ValueError("capture must start with the harness system message")
    cur = _current_user(msgs)
    system = msgs[0]["content"]
    if system_rules:
        system = solver_system(system, system_rules)
    out = [
        {
            "role": "system",
            "content": system + ("\n\n" + suffix if suffix else ""),
        }
    ]
    out += _wire_history(msgs[1:cur], codec, replay=True)
    out.append({"role": "user", "content": msgs[cur]["content"]})
    turns, pending = iter(prior), []
    for m in msgs[cur + 1 :]:
        if m["role"] == "assistant":
            turn = next(turns, None)
            if turn is None:
                raise ValueError(
                    f"capture round {capture.round} has more assistant turns than prior turns"
                )
            wire = _turn_message(turn, codec)
            if not replay_notes:
                wire = {**wire, "content": ""}
                wire.pop("reasoning_content", None)
                wire.pop("reasoning", None)
            pending = [tc["id"] for tc in wire.get("tool_calls") or []]
            out.append(wire)
        elif m["role"] == "tool":
            if not pending:
                raise ValueError(
                    "tool result without a pending tool_call_id (a prior raw_message lost its call)"
                )
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": pending.pop(0),
                    "content": m["content"],
                }
            )
        else:
            out.append({"role": m["role"], "content": m["content"]})
    if next(turns, None) is not None:
        raise ValueError(
            f"capture round {capture.round} has fewer assistant turns than prior turns"
        )
    if pending:
        raise ValueError("a prior tool call has no tool result in the capture")
    return out


def teacher_tools(capture: RoundCapture, codec: ToolNameCodec) -> list[dict]:

    return codec.wire_tools(capture.tools)


def critic_messages(
    public: PublicSession,
    spec: RenderSpec,
    codec: ToolNameCodec,
    prompt: str,
    observed: Sequence[Turn] = (),
) -> list[dict]:

    agent = HarnessAgent(
        spec, tool_map_from_catalog(public.catalog), llm_stub=_NoRender()
    )
    msgs, tools = agent.messages(agent.start(public, _NoEnv()))
    packet = {
        "assistant_system_prompt": msgs[0]["content"],
        "tools": codec.wire_tools(tools),
        "conversation": _wire_history(msgs[1:], codec, replay=False),


        "observed_tool_results": [
            {
                "name": codec.to_wire(t.call["name"]),
                "arguments": t.call["arguments"],
                "result": t.result,
            }
            for t in observed
            if t.call is not None
            and t.result is not None
            and t.call["name"] != "sys.ask_missing_info"
            and (t.validate or {}).get("ok") is True
        ],
    }
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(packet, ensure_ascii=False, indent=1)},
    ]


def episode_end(observed: Sequence[Turn], codec: ToolNameCodec) -> dict:

    executed = [
        t for t in observed if t.call is not None and t.result is not None and (t.validate or {}).get("ok") is True
    ]
    if executed and executed[-1].call["name"] == "sys.ask_missing_info":
        args = executed[-1].call.get("arguments") or {}
        tool = args.get("tool_name")
        try:
            tool = codec.to_wire(tool) if isinstance(tool, str) else tool
        except (KeyError, ValueError):
            pass
        return {"kind": "asked", "tool_name": tool, "params": args.get("params")}
    return {"kind": "stopped_after_calls" if executed else "stopped_without_calls"}


def reviewer_messages(
    public: PublicSession,
    spec: RenderSpec,
    codec: ToolNameCodec,
    prompt: str,
    observed: Sequence[Turn] = (),
) -> list[dict]:

    messages = critic_messages(public, spec, codec, prompt, observed)
    packet = json.loads(messages[1]["content"])
    packet["episode_end"] = episode_end(observed, codec)
    return [messages[0], {"role": "user", "content": json.dumps(packet, ensure_ascii=False, indent=1)}]


class _NoRender:


    def render(self, *args, **kwargs) -> str:
        raise RuntimeError("critic view is not rendered")

    def count_tokens(self, text: str) -> int:
        raise RuntimeError("critic view is not rendered")


class _NoEnv:


    def validate(self, name: str, arguments: dict | None = None) -> dict:
        raise RuntimeError("critic has no environment")

    call = validate

    def get_tool_calls(self) -> list[dict]:
        return []

    def get_state_hash(self) -> str:
        raise RuntimeError("critic has no environment")
