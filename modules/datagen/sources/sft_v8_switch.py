from __future__ import annotations

import argparse
import collections
import hashlib
import json
import zipfile
from pathlib import Path

from modules.datagen.agents.prompts import rules as R
from modules.datagen.agents.prompts.router import (
    RouteDecision,
    decision_record,
    has_conditional,
    oracle_decision,
    oracle_v75pkg,
    route,
    route_v75pkg,
    switched_hint,
    v75pkg_hint,
    with_language,
)
from modules.agent.v75.prompt import RULES_BY_NAME, english_rules_name, english_system
from modules.datagen.contracts.application import PromptSwitchParameters


ENGLISH_HINT_VARIANT = {arm: ("en4", "v75pkg-en-4") if arm.startswith("v75pkg_en4") else ("en3", "v75pkg-en-3")
                        for arm in ENGLISH_SYSTEM_ARMS}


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
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--max-blocks", type=int)
    ap.add_argument(
        "--select",
        choices=["conditional"],
        help="write a v8.4 control subset instead of an arm",
    )
    ap.add_argument(
        "--exclude",
        type=Path,
        action="append",
        default=[],
        help="packet whose sessions are left out",
    )
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--per-sample", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.select:
        res = select_subset(
            a.packet, a.out, a.select, a.exclude, a.limit, a.seed, a.per_sample
        )
    elif a.arm:
        res = build(a.packet, a.out, a.arm, a.max_blocks)
    else:
        ap.error("--arm or --select is required")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0
