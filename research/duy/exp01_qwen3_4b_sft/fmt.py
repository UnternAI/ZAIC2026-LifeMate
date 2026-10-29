from __future__ import annotations

import json
import re

DONE = "DONE"


def _type(v: dict) -> str:
    if "enum" in v:
        return "|".join(map(str, v["enum"]))
    t = v.get("type", "any")
    if isinstance(t, list):
        t = "/".join(t)
    if t == "array":
        return "array<%s>" % _type(v.get("items", {}))
    return t


def tool_names(ctx: dict) -> list[str]:
    names = [n for app in ctx["installed_apps"].values() for n in app["tools"]]
    return names + ["sys.ask_missing_info"]


def result_text(res) -> str:
    return "<tool_response>\n" + json.dumps(res, ensure_ascii=False) + "\n</tool_response>"


def uses_think(model_name: str) -> bool:
    return "instruct" not in model_name.lower()


def prompt_text(msgs: list[dict], n_prompt: int, think: bool = True) -> str:

    return "".join(t for t, _ in render(msgs, n_prompt, think)) + gen_prefix(think)


def parse_call(text: str):

    m = _CALL_RE.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None
    args = obj.get("arguments") or {}
    return {"name": obj["name"], "arguments": args if isinstance(args, dict) else {}}
