from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lifemate.toolcall import parse_output


TOOLS_RE = re.compile(r"<tools>\n(.*?)\n</tools>", re.S)


def catalog_of(prompt: str) -> dict:
    m = TOOLS_RE.search(prompt)
    cat = {}
    for line in (m.group(1).splitlines() if m else []):
        line = line.strip()
        if line.startswith("{"):
            f = json.loads(line).get("function") or {}
            if f.get("name"):
                cat[f["name"]] = f
    return cat


def split_row(segments):
    full = "".join(s for s, _ in segments)
    i = full.rfind(OPEN)
    if i < 0:
        return None
    prompt, rest = full[: i + len(OPEN)], full[i + len(OPEN):]
    if "</think>" not in rest:
        return None
    thinking, action = rest.split("</think>", 1)
    return prompt, thinking.strip(), action


def last_user(prompt: str) -> str:
    parts = re.split(r"<\|im_start\|>user\n(?!<tool_response>)", prompt)
    return parts[-1] if len(parts) > 1 else ""


if __name__ == "__main__":
    main()
