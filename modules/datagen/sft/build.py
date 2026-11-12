from __future__ import annotations

import collections
import hashlib
import json
import random
import re
from pathlib import Path

from modules.datagen.sft.rows import last_user_span
from modules.datagen.sft.rows import source_of
from modules.datagen.sft.rows import split
from modules.datagen.sft.rows import step_of


Key = tuple


def jl(p: Path):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def row_hash(row: dict) -> str:
    return hashlib.sha256(
        json.dumps(row["segments"], ensure_ascii=False).encode()
    ).hexdigest()


def prompt_key(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()


def load_layers(
    dirs: list[Path], priority: dict[str, int]
) -> dict[Key, tuple[str, dict]]:
    out: dict[Key, tuple[str, dict]] = {}
    for d in dirs:
        for key, (packet, r) in load_layer(d, priority).items():
            if key not in out or priority[packet] < priority[out[key][0]]:
                out[key] = (packet, r)
    return out


_SYS_OPEN, _END = "<|im_start|>system\n", "<|im_end|>"


def write_rows(rows: list[dict], out: Path, seed: int) -> str:

    rows = list(rows)
    random.Random(seed).shuffle(rows)
    h = hashlib.sha256()
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            line = (
                json.dumps(
                    {"id": r["id"], "segments": r["segments"]}, ensure_ascii=False
                )
                + "\n"
            )
            f.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()
