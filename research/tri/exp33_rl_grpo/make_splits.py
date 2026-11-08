import argparse
import json
import random
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def behaviour(calls) -> str:
    if not calls:
        return "empty"
    return "ask" if any(c["name"] == "sys.ask_missing_info" for c in calls) else "act"


def apps_called(item) -> set[str]:
    names = [c["name"] for c in item["label"]["tool_calls"]]
    for h in item.get("history") or []:
        names += [c["name"] for c in h.get("tool_calls") or []]
    return {n.split(".")[0] for n in names}


if __name__ == "__main__":
    main()
