from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Literal

SourceKind = Literal["r3", "asr", "text"]


USER_TURN = re.compile(r"<\|im_start\|>user\n(?!<tool_response>)")
ASR_TAG = re.compile(r"<user_speech(?:\s+turn=\"history\")?>")
FUNCTION_NAMES = re.compile(r"<function=([^>\n]+)>")


def split_sft_row(row: dict) -> tuple[str, str, str] | None:

    full = "".join(s for s, _ in row["segments"])
    i = full.rfind(OPEN)
    if i < 0 or "</think>" not in full[i:]:
        return None
    prompt, rest = full[: i + len(OPEN)], full[i + len(OPEN) :]
    th, act = rest.split("</think>", 1)
    return prompt, th.strip(), act


def classify_source(
    row: dict,
    prompt: str,
    *,
    fix_user_speech: bool = False,
) -> SourceKind:
    if row["id"].startswith("r3_"):
        return "r3"
    if fix_user_speech:
        return "asr" if _prompt_has_packaged_speech(prompt) else "text"
    first = (
        prompt.split("<|im_start|>user", 1)[1][:4000]
        if "<|im_start|>user" in prompt
        else ""
    )
    return "asr" if "<user_speech>" in first else "text"


def _prompt_has_packaged_speech(prompt: str) -> bool:
    for m in USER_TURN.finditer(prompt):
        start = m.end()
        end = prompt.find("<|im_end|>", start)
        chunk = prompt[start:end] if end >= 0 else prompt[start:]
        if ASR_TAG.search(chunk):
            return True
    return False


def is_hammer_row(action: str, train_tool_names: set[str]) -> bool:

    names = FUNCTION_NAMES.findall(action)
    return bool(names) and all(n not in train_tool_names for n in names)


def _tool_names_from_catalog_object(cat: object) -> set[str]:
    if not isinstance(cat, dict):
        raise ValueError("catalog must be a JSON object")
    apps = cat.get("apps")
    if not isinstance(apps, list):
        raise ValueError('catalog must have "apps" as a list')
    names: set[str] = set()
    for i, app in enumerate(apps):
        if not isinstance(app, dict):
            raise ValueError(f"apps[{i}] must be an object")
        tools = app.get("tools")
        if not isinstance(tools, list):
            raise ValueError(f'apps[{i}] must have "tools" as a list')
        for j, tool in enumerate(tools):
            if not isinstance(tool, dict):
                raise ValueError(f"apps[{i}].tools[{j}] must be an object")
            name = tool.get("name")
            if not isinstance(name, str):
                raise ValueError(f'apps[{i}].tools[{j}] must have string "name"')
            names.add(name)
    if not names:
        raise ValueError("catalog has no tool names")
    return names


def load_train_tool_names(catalog_path: Path) -> set[str]:
    text = catalog_path.read_text(encoding="utf-8")
    return _tool_names_from_catalog_object(json.loads(text))


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
