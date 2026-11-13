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

    record = {"id": sample_id, "total_s": round(elapsed, 3)}
    stats = getattr(agent, "last_stats", None)
    if isinstance(stats, dict) and stats.get("id") == sample_id:
        record.update({k: v for k, v in stats.items() if k != "id"})
    return record


def timing_summary(records: list[dict]) -> dict:
    """Nearest-rank percentiles of total_s, the count over the 30 s rule and the largest token figures."""
    totals = sorted(r["total_s"] for r in records)
    if not totals:
        return {"samples": 0}

    def pct(q: float) -> float:
        return totals[min(len(totals) - 1, int(q * len(totals)))]

    def biggest(key: str):
        values = [r[key] for r in records if isinstance(r.get(key), (int, float))]
        return max(values) if values else None

    slowest = max(records, key=lambda r: r["total_s"])
    return {"samples": len(totals), "p50_s": pct(0.5), "p90_s": pct(0.9), "p99_s": pct(0.99), "max_s": totals[-1],
            "over_30s": sum(t > 30 for t in totals), "slowest_id": slowest["id"],
            "max_generated_tokens": biggest("generated_tokens"), "max_peak_context_tokens": biggest("peak_context_tokens")}


def write_timing(records: list[dict], path: str) -> None:
    """Write the side log and print its summary line. Runs after the submission file is closed; any failure is printed
    and swallowed, so the timing log can never cost the submission."""
    try:
        write_rows(records, Path(path))
        print("timing_summary=" + json.dumps(timing_summary(records)) + f" -> {path}", flush=True)
    except Exception as e:
        print(f"timing log not written: {e!r}", flush=True)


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
        try:
            timings.append(timing_record(agent, sample["id"], elapsed))
        except Exception as e:
            timings.append({"id": sample["id"], "total_s": round(elapsed, 3), "timing_error": repr(e)})
    print(f"predict_s={time.perf_counter() - predict_started:.3f}", flush=True)
    write_rows(rows, Path(a.out))
    print(f"{len(rows)} lines -> {a.out} (slowest sample {slowest:.1f}s)")
    timing_out = a.out + ".timing.jsonl" if a.timing_out is None else a.timing_out
    if timing_out:
        write_timing(timings, timing_out)


if __name__ == "__main__":
    main()
