from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lifemate.asr import load_cache
from lifemate.data import load_catalog, load_split
from lifemate.llm import TokenizerOnly

REPO = Path(__file__).resolve().parents[2]


def behaviour(calls) -> str:
    if not calls:
        return "empty"
    return "ask" if any(c["name"] == "sys.ask_missing_info" for c in calls) else "act"


def target(item: dict, catalog: dict) -> dict:
    calls = item["label"]["tool_calls"]
    return {"behaviour": behaviour(calls), "writes": [c["name"] for c in calls if catalog.get(c["name"], {}).get("kind") == "write"]}


if __name__ == "__main__":
    main()
