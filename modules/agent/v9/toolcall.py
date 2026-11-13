from __future__ import annotations

import json
import re

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
END_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>")


def _json_or_none(s: str):
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return None


def coerce(value: str, schema: dict | None):

    t = (schema or {}).get("type")
    v = value.strip("\n")
    if t == "string":
        return v
    s = v.strip()
    if t == "integer":
        try:
            return int(s)
        except ValueError:
            try:
                f = float(s)
                return int(f) if f.is_integer() else f
            except ValueError:
                return v
    if t == "number":
        try:
            f = float(s)
            return int(f) if f.is_integer() and re.fullmatch(r"-?\d+", s) else f
        except ValueError:
            return v
    if t == "boolean":
        if s.lower() in ("true", "1", "yes"):
            return True
        if s.lower() in ("false", "0", "no"):
            return False
        return v
    if t in ("array", "object"):
        parsed = _json_or_none(s)
        return parsed if parsed is not None else v
    parsed = _json_or_none(s)
    return parsed if parsed is not None and not isinstance(parsed, str) else v


def _parse_xml(body: str, catalog: dict | None):
    m = FUNC_RE.search(body)
    if not m:
        return None
    name, inner = m.group(1).strip(), m.group(2)
    props = ((catalog or {}).get(name, {}).get("parameters") or {}).get("properties", {})
    args = {k.strip(): coerce(v, props.get(k.strip())) for k, v in PARAM_RE.findall(inner)}
    return name, args


def _parse_json(body: str):
    obj = _json_or_none(body)
    if obj is None and "}" in body:
        obj = _json_or_none(body[: body.rfind("}") + 1])
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        args = _json_or_none(args) or {}
    return obj["name"].strip(), args if isinstance(args, dict) else {}


def parse_output(text: str, catalog: dict | None = None) -> tuple[list[tuple[str, dict]], str]:
    """-> ([(tên tool, arguments)], phần văn bản còn lại). Call hỏng định dạng bị bỏ qua."""
    for t in END_TOKENS:
        text = text.replace(t, "")
    text = THINK_RE.sub("", text)
    calls = []
    for m in TOOL_CALL_RE.finditer(text):
        body = m.group(1).strip()
        call = _parse_xml(body, catalog) if body.startswith("<function=") else _parse_json(body)
        if call:
            calls.append(call)
    content = TOOL_CALL_RE.sub("", text).replace("<tool_call>", "").strip()
    return calls, content
