from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import yaml

from modules.datagen.sources.job_inputs import JobInputs
from modules.datagen.contracts.jobs import JobPacket
from modules.datagen.contracts.jobs import NativeTeacherGen
from modules.datagen.checks.teacher import CHECKER_ID
from modules.datagen.checks.teacher import GoldCall
from modules.datagen.checks.teacher import TeacherSelectionReference
from modules.datagen.checks.teacher import selection_checker_hash
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.contracts.core import provider_schema
from modules.datagen.contracts.operator import InputRef


ROOT_ID = "teacher_packets"

SAFE_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,199}$")


def _jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def apply_history_placeholder(messages: list[dict], placeholder: str) -> list[dict]:
    text = PLACEHOLDERS[placeholder]
    out = []
    for message in messages:
        message = dict(message)
        if (
            message.get("role") == "assistant"
            and message.get("tool_calls")
            and text is not None
            and not message.get("reasoning_content")
        ):
            message["reasoning_content"] = text
        out.append(message)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Convert a Tri teacher packet folder into supplied-job inputs"
    )
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--mode", choices=("temporal", "fidelity", "v8"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--placeholder", choices=tuple(PLACEHOLDERS), default="neutral")
    p.add_argument("--train-labels", type=Path)
    p.add_argument("--holdout", type=Path, default=Path("configs/holdout_0.txt"))
    a = p.parse_args(argv)
    labels = None
    if a.train_labels:
        labels = {x["id"]: x["label"]["tool_calls"] for x in _jsonl(a.train_labels)}
    holdout = (
        set(a.holdout.read_text(encoding="utf-8").split())
        if a.holdout.exists()
        else set()
    )
    print(
        json.dumps(
            build_job_inputs(
                a.packet,
                a.out,
                mode=a.mode,
                placeholder=a.placeholder,
                holdout_ids=holdout,
                train_labels=labels,
            ),
            indent=2,
        )
    )
    return 0
