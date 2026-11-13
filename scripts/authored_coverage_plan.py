from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.authored_wave_plan import plan_family
from modules.datagen.agents import authored as stations
from modules.datagen.sources.authored.pack import AuthoredPack


class SupplementConfig(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    version: Literal[1]
    name: str = Field(pattern=r'^[a-z][a-z0-9_]+$')
    wave: Literal['W3C']
    seed: int
    source_policy: Literal['original_authored_only']
    gate_policy: Literal['inherit_unchanged']
    max_author_check_runs: Literal[8]
    max_repair_check_runs: Literal[6]


class SourcePack(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    family: str = Field(pattern=r'^[a-zA-Z0-9_-]+$')
    base: str
    manifest_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    source_kind: Literal['original_authored']


class Intake(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    version: Literal[1]
    packs: list[SourcePack] = Field(min_length=1, max_length=1000)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dump(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
