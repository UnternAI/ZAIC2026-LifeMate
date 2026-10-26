import json, re, time
from .tools import specs_for, tool_name, fn_name


def _strings(obj, acc):
    if isinstance(obj, dict):
        for v in obj.values():
            _strings(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _strings(v, acc)
    elif isinstance(obj, str):
        acc.add(obj)
    return acc


TEXT_CALL = re.compile(r"([a-z_]+__[a-z_]+)\s*\(?\s*(\{.*?\})\s*\)?", re.S)


def calls_from_text(text, allowed):

    out = []
    for m in TEXT_CALL.finditer(text or ""):
        fn, raw = m.group(1), m.group(2)
        if fn not in allowed:
            continue
        try:
            json.loads(raw)
        except json.JSONDecodeError:
            continue
        out.append({"id": f"t{len(out)}", "type": "function", "function": {"name": fn, "arguments": raw}})
    return out
