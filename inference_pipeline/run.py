from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from pathlib import Path

from common.env import load_samples, new_env
from common.seed import set_seed


DEFAULT_AGENT = "modules.agent.lifemate:LifeMateAgent"


def load_agent(spec: str):
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(mod), cls)()


def submission_row(sample_id: str, env, started: float) -> dict:
    """One submission line. `time` is milliseconds since `started`, before audio is read."""
    return {
        "id": sample_id,
        "tool_calls": env.get_tool_calls(),
        "state_hash": env.get_state_hash(),
        "time": int((time.perf_counter() - started) * 1000),
    }


def predict_sample(agent, sample: dict, split: str) -> tuple[dict, float]:
    """Run one sample on a new ToolEnv. Returns the submission row and elapsed seconds."""
    started = time.perf_counter()
    env = new_env(split, sample["id"])
    try:
        agent.run(sample, env)
    except Exception as e:
        print(f"[{sample['id']}] agent error: {e!r}")
    row = submission_row(sample["id"], env, started)
    elapsed = time.perf_counter() - started
    if elapsed > 30:
        print(f"[{sample['id']}] WARNING {elapsed:.1f}s > 30s limit")
    return row, elapsed


def write_rows(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def timing_record(agent, sample_id: str, elapsed: float) -> dict:
    """Per-stage timing for the side log. Never part of the submission row.

    `total_s` is predict_sample's elapsed span: the row's `time` plus collecting the row. Stage fields come from
    `agent.last_stats` when the agent exposes it for this sample (V75Agent: asr_s, llm_s, tool_s, rounds,
    generated_tokens, capped, ...)."""
    record = {"id": sample_id, "total_s": round(elapsed, 3)}
    stats = getattr(agent, "last_stats", None)
    if isinstance(stats, dict) and stats.get("id") == sample_id:
        record.update({k: v for k, v in stats.items() if k != "id"})
    return record


def timing_summary(records: list[dict]) -> dict:
    totals = sorted(r["total_s"] for r in records)
    if not totals:
        return {"samples": 0}

    def pct(q):
        return totals[min(len(totals) - 1, int(q * len(totals)))]
    return {"samples": len(totals), "p50_s": pct(0.5), "p99_s": pct(0.99), "max_s": totals[-1],
            "over_30s": sum(t > 30 for t in totals), "capped": sum(bool(r.get("capped")) for r in records),
            "max_generated_tokens": max((r.get("generated_tokens") or 0 for r in records), default=0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="public_test")
    ap.add_argument("--agent", default=os.environ.get("AGENT") or DEFAULT_AGENT, help="module:Class implementing modules.agent.base.Agent")
    ap.add_argument("--out", default="submissions/submission.jsonl")
    ap.add_argument("--timing-out", help="per-sample stage timing JSONL (default: <out>.timing.jsonl; '' = off)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    set_seed(a.seed)
    agent = load_agent(a.agent)
    load_started = time.perf_counter()
    agent.setup(a.split)
    print(f"model_load_s={time.perf_counter() - load_started:.3f}", flush=True)
    samples = load_samples(a.split)[: a.limit]

    rows, timings = [], []
    slowest = 0.0
    predict_started = time.perf_counter()
    for sample in samples:
        row, elapsed = predict_sample(agent, sample, a.split)
        slowest = max(slowest, elapsed)
        rows.append(row)
        timings.append(timing_record(agent, sample["id"], elapsed))
    print(f"predict_s={time.perf_counter() - predict_started:.3f}", flush=True)
    write_rows(rows, Path(a.out))
    print(f"{len(rows)} lines -> {a.out} (slowest sample {slowest:.1f}s)")
    timing_out = a.out + ".timing.jsonl" if a.timing_out is None else a.timing_out
    if timing_out:
        try:
            write_rows(timings, Path(timing_out))
            print("timing_summary=" + json.dumps(timing_summary(timings)) + f" -> {timing_out}", flush=True)
        except OSError as e:
            print(f"timing log not written: {e!r}", flush=True)


if __name__ == "__main__":
    main()
