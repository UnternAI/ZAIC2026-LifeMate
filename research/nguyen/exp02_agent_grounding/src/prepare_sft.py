from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lifemate.agent import Agent, AgentConfig
from lifemate.asr import load_cache
from lifemate.data import load_catalog, load_split
from lifemate.fewshot import FewShotBank
from lifemate.llm import TokenizerOnly
from lifemate.prompt import dump_result


def apps_called(x: dict) -> set[str]:

    calls = list(x["label"]["tool_calls"]) + [c for h in x["history"] for c in h.get("tool_calls") or []]
    return {c["name"].split(".", 1)[0] for c in calls} - {"sys"}


def merge(steps: list[tuple[str, str]]):

    segs, pos = [], 0
    for i, (p, c) in enumerate(steps):
        prev = p[:pos]
        if i and not p.startswith(prev):
            return None
        segs.append([p[pos:], 0])
        segs.append([c, 1])
        pos = len(p) + len(c)
        if i + 1 < len(steps) and not steps[i + 1][0].startswith(p + c):
            return None
    return segs


if __name__ == "__main__":
    main()
