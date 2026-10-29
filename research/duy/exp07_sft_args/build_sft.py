from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "outputs"
ASK = "sys__ask_missing_info"
DONE = "Xong."


def current_start(msgs: list[dict]) -> int:

    return max(i for i, m in enumerate(msgs) if m["role"] == "user") + 1


def tool_messages(msgs: list[dict]) -> list[str]:
    return [m["content"] for m in msgs[current_start(msgs):] if m["role"] == "tool"]


def assistant_targets(msgs: list[dict]) -> list[int]:
    return [i for i in range(current_start(msgs), len(msgs)) if msgs[i]["role"] == "assistant"]


def strip_reasoning(m: dict) -> dict:
    return {k: v for k, v in m.items() if k != "reasoning"}


def loss_calls(row: dict) -> list[dict]:

    out = []
    for j in row["targets"]:
        for c in row["messages"][j].get("tool_calls") or []:
            args = c["function"]["arguments"]
            out.append({"name": c["function"]["name"].replace("__", ".", 1),
                        "arguments": json.loads(args) if isinstance(args, str) else args})
    return out


def composition(rows: list[dict]) -> Counter:
    return Counter({x["id"].split("#")[0]: x["behaviour"] for x in rows}.values())


def for_template(msgs: list[dict]) -> list[dict]:

    out = []
    for m in copy.deepcopy(msgs):
        for c in m.get("tool_calls") or []:
            if isinstance(c["function"].get("arguments"), str):
                c["function"]["arguments"] = json.loads(c["function"]["arguments"])
        if "reasoning" in m:
            m["reasoning_content"] = m.pop("reasoning")
        out.append(m)
    return out


if __name__ == "__main__":
    main()
