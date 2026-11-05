import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"


prov_image = cpu_image


BASE = "unsloth/Qwen3.5-4B"

SEEN_PCT = 15
ASK = "sys.ask_missing_info"


def is_held(a: str) -> bool:

    return int(hashlib.sha256(a.encode()).hexdigest(), 16) % 10 == 3


def call_apps(calls) -> set:
    out = set()
    for c in calls or []:
        name = c["name"] if c["name"] != ASK else str((c.get("arguments") or {}).get("tool_name", "sys"))
        out.add(name.split(".")[0])
    return out - {"sys"}
