from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import authored_audit_chunks as chunks


BUDGETS = {"gen2_main": 1828, "gen1_main": 1900}
SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def alive(pid):
    if type(pid) is not int or pid < 1:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        handle.seek(0)
        handle.truncate()
        json.dump({"pid": os.getpid(), "started_at": now()}, handle)
        handle.flush()
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def full_id(value):
    return value if value.startswith(chunks.ID_HEAD) else chunks.ID_HEAD + value


def file_map(spec):
    files = load(spec["args"])["files"]
    indices = spec.get("chunk_indices", list(range(len(files))))
    if len(indices) != len(files) or len(set(indices)) != len(indices):
        raise ValueError("invalid historical chunk_indices")
    return {index: {**f, "ids": [full_id(cid) for cid in f["ids"]]} for index, f in zip(indices, files)}


def histories(snapshot, set_name, spec, explicit):
    paths = {snapshot, *snapshot.parent.parent.glob("*/snapshot.json"), *explicit}
    if spec.get("completed_partition_snapshot"):
        paths.add(Path(spec["completed_partition_snapshot"]))
    paths.update(Path(p) for p in spec.get("prior_snapshots", []))
    found = []
    for candidate in sorted({Path(p).resolve() for p in paths}):
        doc = load(candidate)
        old = doc.get(set_name)
        if old and Path(old["export"]).resolve() == Path(spec["export"]).resolve():
            run = candidate.parent / "runs" / set_name
            receipts = sorted(run.glob("chunk*/*.receipt.json"))
            if receipts or any(run.glob("chunk*.final.json")) or candidate == snapshot:
                found.append((candidate, old, run, receipts))
    return found


def affected(receipt, files):
    parts = str(receipt.get("label", "")).split(":")
    if len(parts) < 2 or not parts[1].isdigit() or int(parts[1]) not in files:
        return {cid for f in files.values() for cid in f["ids"]}
    ids = files[int(parts[1])]["ids"]
    if parts[0] == "rule" and len(parts) >= 3:
        matches = {cid for cid in ids if cid.endswith(parts[2])}
        return matches or set(ids)
    return set(ids)


def source_payloads(snapshot, spec):
    chunks.PROTOCOL = snapshot.parent / "protocol.js"
    expected = dict(chunks.cases_of(Path(spec["export"]), Path(spec["audit_dir"]) / "index.json"))
    seen = {}
    for f in file_map(spec).values():
        if f["n"] != len(f["ids"]):
            raise ValueError("frozen count mismatch")
        for cid in f["ids"]:
            if cid in seen or f["payloads"][cid] != expected[cid] or f["shas"][cid] != chunks.audit_sha(expected[cid]):
                raise ValueError("frozen source/payload/hash mismatch")
            seen[cid] = expected[cid]
    if seen.keys() != expected.keys() or len(seen) != spec["cases"]:
        raise ValueError("frozen case coverage mismatch")
    return seen


if __name__ == "__main__":
    raise SystemExit(main())
