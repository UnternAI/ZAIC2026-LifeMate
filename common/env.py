"""Locate the data package and load the zaic_tools version of a split.

Each split ships its own `zaic_tools` package under the same import name, so only one split can be
loaded per process. `ToolEnv` here is the organisers' function, untouched.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def data_root() -> Path:

    return Path(os.environ.get("DATA_ROOT", REPO_ROOT / "data")).resolve()


_loaded_split = None


def zaic_tools(split: str):
    """Import and return the zaic_tools module of `split`."""
    global _loaded_split
    if _loaded_split not in (None, split):
        raise RuntimeError(f"zaic_tools of {_loaded_split!r} already loaded; use one split per process")
    if _loaded_split is None:
        sys.path.insert(0, str(data_root() / split))
        _loaded_split = split
    import zaic_tools

    return zaic_tools


def new_env(split: str, sample_id: str):
    """One ToolEnv for one sample. Call this exactly once per sample at inference."""
    return zaic_tools(split).ToolEnv(split, sample_id, root=data_root())


def load_samples(split: str) -> list[dict]:
    with open(data_root() / split / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_catalog(split: str) -> dict:
    """{tool_name: tool_schema} for the whole split."""
    with open(data_root() / split / f"{split}_tools_catalog.json", encoding="utf-8") as f:
        cat = json.load(f)
    return {t["name"]: t for app in cat["apps"] for t in app["tools"]}


def audio_path(split: str, rel: str) -> Path:
    return data_root() / split / rel
