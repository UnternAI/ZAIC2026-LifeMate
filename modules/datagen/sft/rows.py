from __future__ import annotations

import json
import re

OPEN = "<|im_start|>assistant\n<think>\n"
USER_TURN_RE = re.compile(r"<\|im_start\|>user\n(?!<tool_response>)")
TOOLS_RE = re.compile(r"<tools>\n(.*?)\n</tools>", re.S)
FN_RE = re.compile(r"<function=([^>]+)>(.*?)</function>", re.S)
PAR_RE = re.compile(r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>", re.S)


def split(row: dict) -> tuple[str, str, str] | None:

    full = "".join(s for s, _ in row["segments"])
    i = full.rfind(OPEN)
    if i < 0 or "</think>" not in full[i:]:
        return None
    prompt, rest = full[: i + len(OPEN)], full[i + len(OPEN) :]
    thinking, action = rest.split("</think>", 1)
    return prompt, thinking.strip(), action


def step_of(prompt: str) -> int:

    return USER_TURN_RE.split(prompt)[-1].count("<tool_response>")


def source_of(row: dict, prompt: str) -> str:

    if row["id"].startswith("r3_"):
        return "r3"
    first = (
        prompt.split("<|im_start|>user", 1)[1][:4000]
        if "<|im_start|>user" in prompt
        else ""
    )
    return "asr" if "<user_speech>" in first else "text"


def last_user_span(prompt: str) -> tuple[int, int] | None:

    starts = [m.end() for m in USER_TURN_RE.finditer(prompt)]
    if not starts:
        return None
    s = starts[-1]
    return s, prompt.find("<|im_end|>", s)


def tool_specs(prompt: str) -> dict[str, dict]:

    m = TOOLS_RE.search(prompt)
    out = {}
    if not m:
        return out
    for line in m.group(1).splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            spec = json.loads(line)
        except json.JSONDecodeError:
            continue
        fn = spec.get("function", spec)
        if "name" in fn:
            out[fn["name"]] = fn
    return out


def coerce(raw: str, schema: dict | None):

    t = (schema or {}).get("type")
    if t in (None, "string"):
        return raw
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw


def action_call(action: str, specs: dict[str, dict]) -> tuple[str, dict] | None:

    m = FN_RE.search(action)
    if not m:
        return None
    name = m.group(1)
    props = ((specs.get(name) or {}).get("parameters") or {}).get("properties") or {}
    return name, {k: coerce(v, props.get(k)) for k, v in PAR_RE.findall(m.group(2))}
