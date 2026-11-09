from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def split(row):
    full = "".join(s for s, _ in row["segments"])
    i = full.rfind(OPEN)
    if i < 0 or "</think>" not in full[i:]:
        return None
    prompt, rest = full[:i + len(OPEN)], full[i + len(OPEN):]
    th, act = rest.split("</think>", 1)
    return prompt, th.strip(), act


def step_of(prompt):
    last = re.split(r"<\|im_start\|>user\n(?!<tool_response>)", prompt)[-1]
    return last.count("<tool_response>")


def src_of(row, prompt):
    if row["id"].startswith("r3_"):
        return "r3"
    first = prompt.split("<|im_start|>user", 1)[1][:4000] if "<|im_start|>user" in prompt else ""
    return "asr" if "<user_speech>" in first else "text"


def last_user_span(prompt):

    starts = [m.end() for m in re.finditer(r"<\|im_start\|>user\n(?!<tool_response>)", prompt)]
    if not starts:
        return None
    s = starts[-1]
    e = prompt.find("<|im_end|>", s)
    return s, e


if __name__ == "__main__":
    main()
