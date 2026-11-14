from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

LENGTH_GATES = ("too_long_v75", "too_long")
GROUP = "long_thinking_samples"


def jl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_diag(path: Path, origin: str, runner_action: bool = False) -> dict:

    out = collections.defaultdict(list)
    for r in jl(path):
        if r.get("error"):
            continue
        now = set(r["now"])
        if runner_action:
            now = {x for x in now if not x.startswith("selection:")} | {x for x in r["rec"] if x.startswith("selection:")}
        out[r["key"]].append((origin, int(r["attempt"]), sorted(now), int(r.get("chars") or 0)))
    return out


def rescue(manifest: list[dict], aod2: list[dict], aod1: dict, gates=LENGTH_GATES) -> tuple[list[dict], collections.Counter]:

    gates, stats, out = set(gates), collections.Counter(), []
    for m in manifest:
        m = dict(m)
        if m["source"] in NO_THINKING:
            k, cand = m["key"], None
            for group in ([x for d in aod2 for x in d.get(k, [])], aod1.get(k, [])):
                ok = [x for x in group if x[2] and set(x[2]) <= gates]
                if ok:
                    cand = min(ok, key=lambda x: (x[3], x[1]))
                    break
            if cand:
                src = "aod1_pass" if cand[0] == "aod1" else "aod2_pass"
                stats[f"{m['source']} -> {src} ({m['kind']})"] += 1
                m.update(source=src, origin=cand[0], attempt=cand[1], long_thinking=True, rc3_source=m["source"],
                         thinking_chars=cand[3])
                m.pop("template_keep", None)
        out.append(m)
    return out, stats


if __name__ == "__main__":
    sys.exit(main())
