from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
import wave


ACTIVE_REPORT = None


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    hashed = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            hashed.update(block)
    return hashed.hexdigest()


def wait_complete(path, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            value = read_json(path)
            if value.get("status") == "complete":
                return value
            if value.get("status") == "failed":
                raise RuntimeError(f"Upstream failed: {path}: {value.get('error', '')}")
        print(f"[wait] upstream completion: {path}", flush=True)
        time.sleep(30)
    raise TimeoutError(path)


def decoder(config):
    return {k: config.get(k, default) for k, default in DEFAULT_DECODE.items()}


def qualifies(row, baseline):
    r, b = row["metrics"], baseline["metrics"]
    return r.get("miss", 0) == 0 and r["wer_l"] < b["wer_l"] and r["cser"] <= b["cser"]


def latency_ids(items, root, count, seed):
    def duration(item):
        paths = [item["audio"]] + [h["audio"] for h in item["history"] if h.get("role") == "user"]
        total = 0.0
        for p in paths:
            with wave.open(str(root / "train" / p), "rb") as wav:
                total += wav.getnframes() / wav.getframerate()
        return total
    ordered = sorted(items, key=lambda x: (-duration(x), x["id"]))
    chosen = [x["id"] for x in ordered[:min(count, 30)]]
    remaining = sorted(x["id"] for x in items if x["id"] not in set(chosen))
    chosen += random.Random(seed).sample(remaining, min(max(count - len(chosen), 0), len(remaining)))
    return chosen


def validate_records(path, expected):
    rows = jsonl(path)
    ids = [r["id"] for r in rows]
    if len(ids) != len(expected) or len(set(ids)) != len(ids) or set(ids) != expected:
        raise ValueError(f"Missing/duplicate/unexpected IDs in {path}")
    for row in rows:
        if set(row) != {"id", "tool_calls", "state_hash"} or not isinstance(row["tool_calls"], list):
            raise ValueError(f"Invalid submission record fields in {path}")
        if not isinstance(row["state_hash"], str) or len(row["state_hash"]) != 64:
            raise ValueError(f"Invalid state hash in {path}")
    return digest(sorted(rows, key=lambda r: r["id"]))


def percentile(values, p):
    ordered = sorted(values)
    return ordered[min(int(p * len(ordered)), len(ordered) - 1)]


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if ACTIVE_REPORT is not None:
            failed = read_json(ACTIVE_REPORT) if ACTIVE_REPORT.is_file() else {}
            failed.update(status="failed", ended_utc=now(), error=str(exc))
            write_json(ACTIVE_REPORT, failed)
        raise
