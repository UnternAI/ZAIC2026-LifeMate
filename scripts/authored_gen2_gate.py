from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import tempfile
from collections import Counter
from pathlib import Path


def newest_pack(root: Path, family: str) -> Path:
    versions = sorted((p for p in (root / "packs" / family).iterdir() if p.is_dir() and p.name[1:].isdigit()), key=lambda p: int(p.name[1:]))
    return versions[-1]


def _overrides(pairs: list[str]) -> dict:

    import yaml

    out: dict = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    return out


def _world(ctx, case):
    from modules.datagen.world.state import WorldSpec

    return WorldSpec.model_validate(ctx.blobs.get_json(case.env.world_sha))


def _lines(block: str | None) -> list[str]:
    from modules.datagen.sources.asr.base import parse_block

    hyps = parse_block(block or "")
    return [hyps["main"], hyps.get("alt_whisper") or hyps["main"]]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
