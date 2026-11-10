from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lmgen.commands import add_config_arg, config_from_args, user_path
from lmgen.schemas.work import ASK_TOOL as ASK

if TYPE_CHECKING:
    from lmgen.harness.backends import Backend
    from lmgen.harness.loop import EpisodeIO
    from lmgen.schemas.work import CaseSpec, Rollout, Track


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("student-rollout", help="student rollouts on vLLM -> packets (C1 hardness, C4, C5)")
    add_config_arg(p)
    p.add_argument("--run", "-r", required=True, help="run whose C2 cases and apps are read (and _student dir written)")
    p.add_argument("--mode", choices=("greedy", "sample"), default="greedy")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--ids", type=user_path, help="file of train ids (only allowed ids are used)")
    src.add_argument("--accepted", action="store_true", help="the run's accepted non-dev_synth C2 sessions")
    p.add_argument("--track", choices=("text", "asr"), default="text", help="track of --ids items")
    p.add_argument("--k", type=int, help="samples per item in sample mode (default cases.c5.k)")
    p.add_argument("--out", type=user_path, required=True)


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
        elif t.result is not None and not any(call_match(t.call, g, tools) for g in gold):
            out.append({"type": "extra_read", "round": t.round})
    return out


def packet(case: CaseSpec, rollout: Rollout, k: int) -> dict:

    from lmgen.score.breakpoint import breakpoint, policy_class, round_calls
    from lmgen.score.lb import score_sample_lb

    tools = {t["name"]: t for a in case.public.catalog["apps"] for t in a["tools"]}
    gold = list(case.gold.calls)
    env_calls = list(rollout.env_calls)
    lb = score_sample_lb(env_calls, rollout.final_hash, gold, case.gold.final_hash, tools)
    last = rollout.turns[-1].round if rollout.turns else 0
    return {"case_id": case.case_id, "track": rollout.track, "k": k,
            "rounds": [{"prompt_sha1": t.capture_sha1, "student_text": t.student_text, "thinking": t.note}
                       for t in rollout.turns],
            "env_calls": env_calls, "final_hash": rollout.final_hash, "lb": lb,
            "class": policy_class(env_calls, gold, lb == 1.0, tools),
            "breakpoint": breakpoint(round_calls(rollout), gold, tools, last),
            "mistakes": mistakes(rollout, gold, tools)}


def cell_weights(ledger_path: Path, items: list[tuple[str, str, str]], packets: list[dict]) -> dict[str, dict]:

    con = sqlite3.connect(f"file:{ledger_path}?mode=ro", uri=True)
    try:
        slots = con.execute("SELECT cell_key, disposition FROM slots WHERE case_='c2' AND disposition IS NOT NULL")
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
    return {c: {"student_fail": f / n, "teacher_pass": passed[c][0] / max(passed[c][1], 1), "n": n}
            for c, (f, n) in sorted(fails.items())}


def run(args: argparse.Namespace) -> int:
    from lmgen.cases.base import session_case, train_samples
    from lmgen.cases.c5_rft import sample_seed, vllm_backend
    from lmgen.commands.run import asr_channels
    from lmgen.config import recipe_identity
    from lmgen.harness.adapter import TokenizerLLM, render_spec
    from lmgen.harness import rows
    from lmgen.harness.loop import EpisodeIO
    from lmgen.ledger.blobs import BlobStore
    from lmgen.ledger.db import Ledger
    from lmgen.orchestrate.ladder import make_env
    from lmgen.paths import run_dir
    from lmgen.plan.splits import build_splits
    from lmgen.world.runtime import get_runtime

    cfg = config_from_args(args)
    rd, own = run_dir(cfg, args.run), run_dir(cfg, f"{args.run}_student", create=True)
    view = Ledger(rd.ledger, None, create=False) if rd.ledger.exists() else None
    splits = build_splits(cfg)
    store = Store(rt=get_runtime(), asr=asr_channels(cfg), ledger=view, blobs=BlobStore(rd.blobs), run=rd,
                  splits=splits)
    if args.accepted:
        if view is None:
            print(f"student-rollout: no ledger at {rd.ledger}")
            return 1
        items = accepted_items(store)
    else:
        allowed = splits.allowed_ids
        wanted = Path(args.ids).read_text(encoding="utf-8").split()
        items = [(i, args.track, "") for i in wanted if i in allowed and i in train_samples()]
    k_n = 1 if args.mode == "greedy" else (args.k or cfg.cases.c5.k)
    temperature = 0.0 if args.mode == "greedy" else cfg.cases.c5.temperature
    make_backend = vllm_backend(cfg)
    tok = rows.load_tokenizer(render_spec(cfg, "text", "train").tokenizer_path())
    packets: list[dict] = []
    with Ledger(own.ledger, recipe_identity(cfg), create=True) as led:
        io = EpisodeIO(ledger=led, blobs=BlobStore(own.blobs), llm=TokenizerLLM(tok))
        for cid, track, _ in items:
            case = session_case(store, cid, track)
            spec = render_spec(cfg, track, "infer")
            for k in range(k_n):
                backend = make_backend(spec, sample_seed(cid, k), temperature)
                packets.append(asyncio.run(rollout_packet(case, track, make_env(store, case), backend, io, spec, k)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in packets), encoding="utf-8")
    if args.accepted:
        weights = cell_weights(rd.ledger, items, packets)
        (args.out.parent / "cell_weights.json").write_text(json.dumps(weights, indent=2) + "\n", encoding="utf-8")
    print(f"student-rollout: {len(packets)} packets -> {args.out}")
    return 0
