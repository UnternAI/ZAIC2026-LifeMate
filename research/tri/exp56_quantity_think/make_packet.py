from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from lifemate.agent import Agent, AgentConfig
from lifemate.data import load_catalog, load_split
from lifemate.spoken import to_spoken
from queg_more import pclass, walk


def empty_keys(sft: Path) -> set:

    import re
    out = set()
    for r in map(json.loads, open(sft, encoding="utf-8")):
        if len(r["segments"]) != 3:
            continue
        pre = r["segments"][0][0]
        first = pre.split("<|im_start|>user", 1)[1][:4000] if "<|im_start|>user" in pre else ""
        if "<user_speech>" in first:
            continue
        last = re.split(r"<\|im_start\|>user\n(?!<tool_response>)", pre)[-1]
        out.add((r["id"], last.count("<tool_response>")))
    return out


if __name__ == "__main__":
    main()
