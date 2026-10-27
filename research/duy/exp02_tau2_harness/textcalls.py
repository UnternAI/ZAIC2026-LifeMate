from __future__ import annotations

import json
import re

_TOOL_CALL = re.compile(r"<(tool_call|call)>\s*(.*?)\s*(?:</\1>|$)", re.S)
_XML_FN = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.S)
_XML_PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def _xml_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _parse_block(block: str):

    fn = _XML_FN.search(block)
    if fn:
        return fn.group(1), {k: _xml_value(v) for k, v in _XML_PARAM.findall(fn.group(2))}
    try:
        obj = json.loads(block)
        return str(obj.get("name", "")), obj.get("arguments", {})
    except (json.JSONDecodeError, AttributeError):
        name = re.search(r'"name"\s*:\s*"([^"]+)"', block)
        return (name.group(1), "<invalid>") if name else None


def parse_text_calls(content: str) -> tuple[list[tuple[str, object]], str]:

    calls = [c for c in (_parse_block(body) for _, body in _TOOL_CALL.findall(content)) if c]
    return calls, _TOOL_CALL.sub("", content).strip()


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
