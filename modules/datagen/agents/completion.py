from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import replace
import json
from typing import TYPE_CHECKING

from pydantic import ValidationError

from modules.datagen.contracts.completion import CompletionReview
from modules.datagen.contracts.completion import CompletionVerdict
from modules.datagen.contracts.completion import SemanticCompletionVerdict
from modules.datagen.agents.repair_base import _unique_object

if TYPE_CHECKING:
    from modules.datagen.runtime.episode.backends import Decision
    from modules.datagen.runtime.episode.backends import TeacherBackend
    from modules.datagen.contracts.episodes.work import RoundCapture
    from modules.datagen.contracts.episodes.work import Turn


def _visible_write_facts(capture, prior, tools):

    if tools is None:
        return []
    latest = max(
        (
            i
            for i, message in enumerate(capture.messages)
            if message.get("role") == "user"
        ),
        default=-1,
    )
    shown = {tool.get("function", {}).get("name") for tool in capture.tools}
    facts = []
    for index in range(latest + 2, len(capture.messages)):
        message, assistant = capture.messages[index], capture.messages[index - 1]
        calls = assistant.get("tool_calls") or ()
        if (
            message.get("role") != "tool"
            or assistant.get("role") != "assistant"
            or len(calls) != 1
        ):
            continue
        call = calls[0].get("function", {})
        name = call.get("name")
        if name not in shown or tools.get(name, {}).get("kind") != "write":
            continue
        try:
            result = json.loads(message.get("content", ""))
        except (TypeError, ValueError):
            continue
        if not isinstance(result, dict) or result.get("ok") is False:
            continue
        bound = any(
            getattr(turn, "call", None) == call
            and getattr(turn, "result", None) == result
            and (getattr(turn, "validate", None) or {}).get("ok") is True
            for turn in prior
        )
        if bound:
            facts.append(
                {
                    "tool": name,
                    "arguments": call.get("arguments", {}),
                    "result": result,
                    "result_index": index,
                }
            )
    return facts
