from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path

from common.env import load_samples, new_env
from common.seed import set_seed


def load_agent(spec: str):
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(mod), cls)()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="public_test")
    ap.add_argument("--agent", default="modules.agent.base:NoopAgent", help="module:Class implementing modules.agent.base.Agent")
    ap.add_argument("--out", default="submissions/submission.jsonl")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    set_seed(a.seed)
    agent = load_agent(a.agent)
    agent.setup(a.split)
    samples = load_samples(a.split)[: a.limit]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)

    slowest = 0.0
    with open(a.out, "w", encoding="utf-8") as fout:
        for s in samples:
            t0 = time.perf_counter()
            env = new_env(a.split, s["id"])
            try:
                agent.run(s, env)
            except Exception as e:
                print(f"[{s['id']}] agent error: {e!r}")
            dt = time.perf_counter() - t0
            slowest = max(slowest, dt)
            if dt > 30:
                print(f"[{s['id']}] WARNING {dt:.1f}s > 30s limit")
            row = {"id": s["id"], "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash()}
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(samples)} lines -> {a.out} (slowest sample {slowest:.1f}s)")


if __name__ == "__main__":
    main()
