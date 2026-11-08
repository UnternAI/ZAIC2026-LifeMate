from __future__ import annotations

import json
import re

ASK = "sys.ask_missing_info"


def _props(spec: dict) -> dict:
    return ((spec or {}).get("parameters") or {}).get("properties") or {}


def _seen(value, text: str) -> bool:
    if not text:
        return False
    if json.dumps(value, ensure_ascii=False) in text:
        return True
    if isinstance(value, str) and value:
        return re.search(rf"(?<![\w-]){re.escape(value)}(?![\w-])", text) is not None
    if isinstance(value, int) and not isinstance(value, bool):
        return re.search(rf"(?<!\d){value}(?!\d)", text) is not None
    return False


def _query_ints(query: str) -> list[int]:
    return [int(x) for x in re.findall(r"(?<![\w-])\d+(?![\w-])", query or "")]


def _enum_hits(query: str, enum: list) -> list:
    found = []
    for item in enum:
        if re.search(rf"(?<![\w]){re.escape(str(item).casefold())}(?![\w])", (query or "").casefold()):
            found.append(item)
    return found


def evidence_parts(ep) -> tuple[str, str]:

    xref = [ep.query or ""]
    numbers = [ep.query or ""]
    xref.append(json.dumps(ep.item.get("context"), ensure_ascii=False))
    xref.append(json.dumps(ep.item.get("history"), ensure_ascii=False))
    for turn in ep.item.get("history") or []:
        if turn.get("role") == "user":
            numbers.append(turn.get("text") or "")
        for result in turn.get("tool_results") or []:
            blob = json.dumps(result, ensure_ascii=False)
            xref.append(blob)
            numbers.append(blob)
    for message in ep.messages:
        if message.get("role") in ("user", "tool"):
            blob = message.get("content") or ""
            xref.append(blob)
            numbers.append(blob)
    return "\n".join(xref), "\n".join(numbers)


def unresolved_block(ep) -> bool:

    messages = list(ep.messages)
    if messages and messages[-1].get("role") == "assistant" and not messages[-1].get("tool_calls"):
        messages = messages[:-1]
    trailing = []
    for message in reversed(messages):
        if message.get("role") == "assistant":
            break
        if message.get("role") == "tool":
            trailing.append(message.get("content") or "")
    return bool(trailing) and all(BLOCK in item for item in trailing)
