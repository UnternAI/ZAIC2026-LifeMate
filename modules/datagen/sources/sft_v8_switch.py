from __future__ import annotations

import argparse
import collections
import hashlib
import json
import zipfile
from pathlib import Path

from modules.datagen.agents.prompts import rules as R
from modules.datagen.agents.prompts.router import (
    decision_record,
    oracle_decision,
    route,
    switched_hint,
)

from modules.datagen.contracts.application import PromptSwitchParameters

ARMS = ("router", "oracle")


def _jl(p: Path):
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--packet", type=Path, required=True, help="v8.4 packet (control arm A)"
    )
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--max-blocks", type=int)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    print(
        json.dumps(
            build(a.packet, a.out, a.arm, a.max_blocks), ensure_ascii=False, indent=1
        )
    )
    return 0
