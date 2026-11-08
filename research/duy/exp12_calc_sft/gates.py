from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta

ISO_FULL = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?([+-]\d{2}:\d{2}|Z)?$")


def g1_issue(tool: str, args: dict, schema: dict, seen_text: str, calc_results: list[str],
             request: str) -> tuple[str, str] | None:

    if not CUE.search(request or ""):
        return None
    props = (schema.get("parameters") or {}).get("properties") or {}
    for k, v in (args or {}).items():
        if not isinstance(v, str) or not ISO_FULL.match(v) or "x-ref" in props.get(k, {}):
            continue
        if v in seen_text or v in calc_results:
            continue
        return k, v
    return None


def g1_message(tool: str, arg: str, value: str) -> str:
    return G1_MSG.format(arg=arg, value=value, tool=tool)


def seen_text_of(messages: list[dict]) -> str:

    parts = []
    for m in messages:
        if isinstance(m.get("content"), str):
            parts.append(m["content"])
        for c in m.get("tool_calls") or []:
            parts.append(json.dumps(c["function"].get("arguments"), ensure_ascii=False))
    return "\n".join(parts)
