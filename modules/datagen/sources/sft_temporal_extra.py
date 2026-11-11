from __future__ import annotations

import argparse
import ast
import collections
import json
import re
from datetime import date
from pathlib import Path

from common.env import REPO_ROOT
from common.env import load_samples

from modules.datagen.checks.thinking.temporal import check_temporal
from modules.datagen.sources.train_steps import MODEL
from modules.datagen.sources.train_steps import behaviour
from modules.datagen.sources.train_steps import write_packet
from modules.datagen.sources.train_temporal import TEACHER_HINT

FN_RE = re.compile(r"<function=([^>]+)>(.*?)</function>", re.S)
PAR_RE = re.compile(r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>", re.S)


def jl(p: Path):
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def row_call(row: dict) -> tuple[str, str, str, dict] | None:

    prompt = "".join(t for t, m in row["segments"] if not m)
    comp = "".join(t for t, m in row["segments"] if m)
    m = FN_RE.search(comp)
    if not m or m.group(1) == "sys.ask_missing_info":
        return None
    thinking = comp.split("</think>")[0] if "</think>" in comp else ""
    return prompt, thinking, m.group(1), dict(PAR_RE.findall(m.group(2)))


def with_hint(body: dict, strip_old: bool) -> dict:
    msgs = [dict(m) for m in body["messages"]]
    sys_c = msgs[0]["content"]
    if strip_old and OLD_R3_HINT in sys_c:
        sys_c = sys_c[: sys_c.index(OLD_R3_HINT)]
    msgs[0]["content"] = sys_c + TEACHER_HINT
    return {"model": MODEL, "messages": msgs, "tools": body["tools"]}


USER_RE = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.S)


def with_sft_users(body: dict, prompt: str) -> dict | None:

    users = [
        u for u in USER_RE.findall(prompt) if not u.startswith("<tool_response>")
    ]
    msgs = [dict(m) for m in body["messages"]]
    idx = [i for i, m in enumerate(msgs) if m["role"] == "user"]
    if len(idx) != len(users):
        return None
    for i, u in zip(idx, users):
        msgs[i]["content"] = u
    return {**body, "messages": msgs}
