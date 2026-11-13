from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modules.agent.v75 import prompt as AP
from modules.datagen.agents.prompts.rules import THINKING_HINTS_V8
from modules.datagen.sft.render import GEN_OPEN, load_template, render_row

THINK_CLOSE = "\n</think>\n\n"


def jl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def strip_hint(system: str) -> str:
    for h in THINKING_HINTS_V8:
        if system.endswith(h):
            return system[: -len(h)]
    raise ValueError("system prompt does not end with a known teacher hint")


def aod2_messages(body: dict) -> list[dict]:
    msgs = [dict(m) for m in body["messages"]]
    s = strip_hint(msgs[0]["content"])
    for old in (AP.RULES_V2US_EN2_AOD2, AP.RULES_V2US_EN2_AOD):
        if s.startswith(old):
            msgs[0]["content"] = AP.RULES_V2US_EN2_AOD2 + s[len(old):]
            break
    else:
        raise ValueError("system prompt does not start with the aod rules")
    for m in msgs:
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or {}
            if isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.loads(fn["arguments"])
    return msgs


if __name__ == "__main__":
    raise SystemExit(main())
