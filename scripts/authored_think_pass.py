from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import authored_reply_pass as rp
from authored_reply_gate import context_text, explain

TERMINAL = ("stop", "no_call")


def load_cfg(args: argparse.Namespace) -> tuple[Any, list[str], str]:

    cfg, used, commit = rp.load_cfg(args)
    tree = rp.engine_tree()
    changes = {}
    for name in ("c2_authored_pack", "c2_authored_distractors"):
        value = getattr(cfg, name, None)
        if value and not Path(value).is_absolute():
            changes[name] = str((tree / value).resolve())
            used.append(f"{name}={json.dumps(changes[name])}")
    tokenizer = cfg.pins.tokenizer_dir
    if tokenizer and not Path(tokenizer).is_absolute():
        path = str((tree / tokenizer).resolve())
        changes["pins"] = cfg.pins.model_copy(update={"tokenizer_dir": path})
        used.append(f"pins.tokenizer_dir={json.dumps(path)}")
    return cfg.model_copy(update=changes), used, commit


def collect_run(run_path: Path, admit: str) -> tuple[list[dict], Counter]:

    from modules.datagen.pipelines.native.ladder import load_rollout
    from modules.datagen.runtime.paths import run_layout
    from modules.datagen.runtime.storage.episode_store.blobs import BlobStore
    from modules.datagen.sft.episodes import load_accepted, sql

    rd = run_layout(run_path.resolve())
    acc = load_accepted(rd, admit=admit)
    accepted = {a for pid, p in acc.slots.items() if acc.keeps(pid) for a in p["fields"].get("accepted_attempts", ())}
    blobs, found = BlobStore(rd.blobs), {}
    for attempt_id, track, sha in sql(rd.ledger, "SELECT attempt_id, track, rollout_sha FROM attempts"):
        if attempt_id in accepted:
            rollout = load_rollout(blobs, sha)
            found[(rollout.case_id, track)] = (attempt_id, track, rollout)
    prompts = rp.row_prompts(rd.rows)
    items, skipped = [], Counter()
    for key in sorted(found):
        got, why = items_of(rd.root.name, *found[key], prompts)
        items.extend(got)
        skipped.update(why)
    return items, skipped


def read_kept(paths: list[str]) -> set[tuple[str, str]]:

    out = set()
    for name in paths:
        path = Path(name)
        if not path.is_file():
            raise SystemExit(f"--skip-kept: no such file {path}")
        out.update((r["row_id"], r["prompt_sha1"]) for r in rp.read_jsonl(path) if r.get("kept") is True)
    return out


def canonical(value: dict) -> str:

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def judge(decision: Any, item: dict, grade: Callable, gate: Callable = explain) -> tuple[str | None, dict]:

    raw_calls = (decision.raw_message or {}).get("tool_calls") or []
    reasons = list(decision.issues)
    call, gold = decision.call, item["gold"]
    if gold is not None:
        if len(raw_calls) != 1:
            reasons.append(f"tool_call_count:{len(raw_calls)}")
        if call is None or call["name"] != gold["name"]:
            reasons.append("tool_name_mismatch")
        elif canonical(call["arguments"]) != canonical(gold["arguments"]):
            reasons.append("arguments_mismatch")
    elif raw_calls or call is not None:
        reasons.append(f"tool_call_count:{len(raw_calls) or 1}")

    if not reasons:
        verdict = grade(item["capture"], decision)
        if not verdict.passed:
            reasons.extend(verdict.reasons or ("checker_failed_without_reasons",))
    reply, details = None, {}
    if item["kind"] in TERMINAL:
        reply, details = rp.judge(decision, item, gate, context_text(item["capture"].messages))
        reasons.extend(details["reasons"])
    reasoning = decision.reasoning
    if not isinstance(reasoning, str) or not reasoning.strip():
        reasons.append("empty_thinking")
    if decision.note != reasoning:
        reasons.append("native_reasoning_mismatch")
    return reply, {**details, "reasons": list(dict.fromkeys(reasons))}


def complete_record(rec: dict) -> dict:

    draws = rec["draws"]
    kept = rec["status"] == "pass"
    usage = [d["usage"] for d in draws if d.get("usage")]
    return {
        **rec, "kept": kept, "thinking": rec.get("thinking") if kept else None,
        "reply": rec.get("reply") if kept and rec["kind"] in TERMINAL else None,
        "draws_used": len(draws),
        "refusals": [{"draw": d["k"] + 1, "reasons": d["reasons"] or [d["error"]]}
                     for d in draws if d["reasons"] or d.get("error")],

        "requests_sent": sum(bool(d.get("request_sha256") or d.get("usage")) for d in draws),
        "requests_unknown": sum(bool(d.get("error")) and not d.get("usage") for d in draws),
        "usage": {k: sum(u[k] for u in usage) for k in ("prompt_tokens", "completion_tokens")},
    }


async def solve_item(item: dict, backend: Any, grade: Callable, draws: int, state: dict,
                     gate: Callable = explain) -> dict:

    winner: dict = {}

    def judge_one(decision: Any) -> tuple[str | None, dict]:
        reply, verdict = judge(decision, item, grade, gate)
        if not verdict["reasons"]:
            winner.update(thinking=decision.reasoning, reply=reply)
        return reply, verdict

    rec = await rp.solve_item(item, backend, judge_one, draws, state)
    return complete_record({**rec, **winner})


def summary(records: list[dict], draws: int = 6) -> dict:

    def counts(group: list[dict]) -> dict:
        kept = [r for r in group if r["kept"]]
        lengths = sorted(len(r["thinking"]) for r in kept)
        return {
            "items": len(group), "kept": len(kept),
            "kept_on_draw": {str(k): sum(r["draws_used"] == k for r in kept) for k in range(1, draws + 1)},
            "refusal_reasons": dict(Counter(x for r in group for f in r["refusals"] for x in f["reasons"])),
            "requests_sent": sum(r["requests_sent"] for r in group),
            "requests_unknown": sum(r["requests_unknown"] for r in group),
            "draws_used": sum(r["draws_used"] for r in group),
            "thinking_chars": {f"p{q}": rp._pct(lengths, q / 100) for q in (10, 50, 90)},
        }

    return {
        **counts(records), "by_kind": {k: counts([r for r in records if r["kind"] == k]) for k in KINDS},
        "by_status": dict(Counter(r["status"] for r in records)),
        "usage": {k: sum(r["usage"][k] for r in records) for k in ("prompt_tokens", "completion_tokens")},
    }


def write_report(out: Path, records: list[dict], draws: int, **metadata: Any) -> dict:

    report = {**metadata, **summary(records, draws), "draws": draws}
    text = json.dumps(report, ensure_ascii=False, indent=1, default=str) + "\n"
    (out / "think_report.json").write_text(text, encoding="utf-8")
    (out / "thinking.txt").write_text(text, encoding="utf-8")
    return report


def add_options(parser: argparse.ArgumentParser) -> None:

    parser.add_argument("--env-file", required=True)
    parser.add_argument("--settings")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--draws", type=int, default=6)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--only-rows", nargs="+")
    parser.add_argument("--only-sessions", help="one case/session id per line")
    parser.add_argument("--kinds", default=",".join(KINDS))
    parser.add_argument("--skip-kept", nargs="+")
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--effort", default="low")
    parser.add_argument("--admit", choices=("ledger", "candidate"), default="candidate")
    parser.add_argument("--allow-code-mismatch", action="store_true")
    parser.add_argument("--dry-run", action="store_true")


def validate_options(args: argparse.Namespace) -> None:

    if args.draws < 1 or args.skip < 0 or (args.limit is not None and args.limit < 0):
        raise SystemExit("--draws must be positive; --skip and --limit must be nonnegative")
    if args.concurrency is not None and args.concurrency < 1:
        raise SystemExit("--concurrency must be positive")
    if not set(args.kinds.split(",")) <= set(KINDS):
        raise SystemExit(f"--kinds must be a comma-separated subset of {','.join(KINDS)}")


if __name__ == "__main__":
    sys.exit(main())
