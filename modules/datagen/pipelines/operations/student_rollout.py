from __future__ import annotations

from modules.datagen.runtime.storage.readonly import readonly_uri

import argparse
import asyncio
import json
import sqlite3
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any

from modules.datagen.pipelines.operations import config_from_args
from modules.datagen.contracts.episodes.work import ASK_TOOL as ASK

if TYPE_CHECKING:
    from modules.datagen.runtime.episode.backends import Backend
    from modules.datagen.graphs.native_episode import EpisodeIO
    from modules.datagen.contracts.episodes.work import CaseSpec
    from modules.datagen.contracts.episodes.work import Rollout
    from modules.datagen.contracts.episodes.work import Track


@dataclass
class Store:


    rt: Any
    asr: dict
    ledger: Any
    blobs: Any
    run: Any
    splits: Any


def mistakes(rollout: Rollout, gold: list[dict], tools: dict[str, dict]) -> list[dict]:

    from common.scoring import call_match

    out = []
    for t in rollout.turns:
        if t.call is None or (tools.get(t.call["name"]) or {}).get("kind") != "read":
            continue
        if t.validate is not None and not t.validate.get("ok", True):
            out.append({"type": "schema_rejected_read", "round": t.round})
        elif t.result is not None and not any(
            call_match(t.call, g, tools) for g in gold
        ):
            out.append({"type": "extra_read", "round": t.round})
    return out


def packet(case: CaseSpec, rollout: Rollout, k: int) -> dict:

    from modules.datagen.evaluation.scoring.breakpoint import breakpoint
    from modules.datagen.evaluation.scoring.breakpoint import policy_class
    from modules.datagen.evaluation.scoring.breakpoint import round_calls
    from modules.datagen.evaluation.scoring.lb import score_sample_lb

    tools = {t["name"]: t for a in case.public.catalog["apps"] for t in a["tools"]}
    gold = list(case.gold.calls)
    env_calls = list(rollout.env_calls)
    lb = score_sample_lb(
        env_calls, rollout.final_hash, gold, case.gold.final_hash, tools
    )
    last = rollout.turns[-1].round if rollout.turns else 0
    return {
        "case_id": case.case_id,
        "track": rollout.track,
        "k": k,
        "attempt_id": rollout.attempt_id,
        "terminal": rollout.terminal,
        "review_only": True,
        "rounds": [
            {
                "prompt_sha1": t.capture_sha1,
                "student_text": t.student_text,
                "thinking": t.note,
            }
            for t in rollout.turns
        ],
        "env_calls": env_calls,
        "final_hash": rollout.final_hash,
        "lb": lb,
        "class": policy_class(env_calls, gold, lb == 1.0, tools),
        "breakpoint": breakpoint(round_calls(rollout), gold, tools, last),
        "mistakes": mistakes(rollout, gold, tools),
    }


def cell_weights(
    ledger_path: Path, items: list[tuple[str, str, str]], packets: list[dict]
) -> dict[str, dict]:

    con = sqlite3.connect(readonly_uri(ledger_path), uri=True)
    try:
        slots = con.execute(
            "SELECT cell_key, disposition FROM slots WHERE case_='c2' AND disposition IS NOT NULL"
        )
        passed: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for cell, disp in slots.fetchall():
            passed[cell][0] += disp == "accepted"
            passed[cell][1] += 1
    finally:
        con.close()
    cell_of = {(cid, track): cell for cid, track, cell in items}
    fails: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for pk in packets:
        cell = cell_of.get((pk["case_id"], pk["track"]))
        if cell:
            fails[cell][0] += pk["lb"] < 1.0
            fails[cell][1] += 1
    return {
        c: {
            "student_fail": f / n,
            "teacher_pass": passed[c][0] / max(passed[c][1], 1),
            "n": n,
        }
        for c, (f, n) in sorted(fails.items())
    }


def planned_rollouts(
    recipe: Any,
    items: list[tuple[str, str, str]],
    *,
    mode: str,
    k: int,
    case_hashes: list[str],
) -> list[Any]:

    from modules.datagen.sources.base import plan_row

    ctx = SimpleNamespace(recipe=recipe)
    return [
        plan_row(
            ctx,
            "c5",
            cell or None,
            f"student_rollout|{mode}|{k}|{cid}|{track}|{case_hash}",
            (track,),
        )
        for (cid, track, cell), case_hash in zip(items, case_hashes, strict=True)
    ]
