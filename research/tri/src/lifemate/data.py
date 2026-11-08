from __future__ import annotations

import json
import sys
import wave
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tools_from_catalog(cat: dict) -> dict[str, dict]:

    out = {}
    for app in cat["apps"]:
        info = {k: app[k] for k in APP_FIELDS if k in app}
        for t in app["tools"]:
            out[t["name"]] = {**t, "app_info": info}
    return out


def load_catalog(root: Path, split: str) -> dict[str, dict]:

    return tools_from_catalog(json.load(open(root / split / f"{split}_tools_catalog.json", encoding="utf-8")))


def load_apps(root: Path, split: str) -> dict[str, dict]:

    cat = json.load(open(root / split / f"{split}_tools_catalog.json", encoding="utf-8"))
    return {app["id"]: {k: app[k] for k in APP_FIELDS if k in app} for app in cat["apps"]}


def import_tool_env(root: Path, split: str):

    sys.path.insert(0, str(root / split))
    from zaic_tools import ToolEnv
    return ToolEnv


def allowed_tools(item: dict) -> list[str]:
    names = [t for app in item["context"]["installed_apps"].values() for t in app["tools"]]
    return names + ["sys.ask_missing_info"]


def user_audio_paths(item: dict) -> list[str]:

    paths = [h["audio"] for h in item.get("history", []) if h.get("role") == "user" and h.get("audio")]
    return paths + [item["audio"]]
