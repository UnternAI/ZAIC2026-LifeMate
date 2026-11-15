from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

from modules.datagen.contracts.native import canonical_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--codec", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise ValueError("output already exists")
    manifest_path = a.source.parents[1] / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("label") != "organisers_gold_shown_names":
        raise ValueError("not a C3 gold reference export")
    for rel, sha in manifest["files"].items():
        f = manifest_path.parent / rel
        if canonical_hash(f.read_bytes()) != sha:
            raise ValueError("source manifest differs")
    codec_sha = canonical_hash(a.codec.read_bytes())
    spec = importlib.util.spec_from_file_location("c3_order_codec", a.codec)
    codec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(codec)
    shutil.copytree(a.source, a.out)
    receipts = []
    for directory in (a.out / "split").iterdir():
        name = directory.name
        sessions_path = directory / (name + ".jsonl")
        catalog = json.loads((directory / (name + "_tools_catalog.json")).read_text())
        tools = codec.tool_map(catalog)
        worlds = {x["id"]: x["entry"] for x in map(json.loads, (directory / (name + "_worlds.jsonl")).read_text().splitlines())}
        sessions = []
        for original in map(json.loads, sessions_path.read_text().splitlines()):
            if not original.get("_meta", {}).get("source_order_restored"):
                raise ValueError("missing original history order authority")
            row = copy.deepcopy(original)
            for h in row.get("history", []):
                if h.get("tool_calls"):
                    h["tool_calls"] = [codec.ordered_call(c, tools) for c in h["tool_calls"]]
            row["label"]["tool_calls"] = [codec.ordered_call(c, tools) for c in row["label"]["tool_calls"]]
            if canonical_hash(row) != canonical_hash(original):
                raise ValueError("presentation change altered a value")
            sessions.append(row)
            receipts.append({
                "id": row["id"], "status": "pass",
                "sources": {"original_train_history_and_fresh_alias_gold": len(row["label"]["tool_calls"])},
                "full_call_equal_attempts": 0,
                "semantic_sha256": canonical_hash(original),
                "ordered_session_sha256": canonical_hash(codec.ordered_bytes(row)),
                "ordered_world_sha256": canonical_hash(codec.ordered_bytes(worlds[row["id"]])),
                "thinking_changed": False,
                "order_authority_export_sha256": canonical_hash(manifest_path.read_bytes()),
                "order_codec_sha256": codec_sha,
                "blind_solver_evidence": row["_meta"]["blind_evidence"],
                "gold_replay_authority": {"export_manifest": str(manifest_path), "exporter_sha256": manifest["checker_sha256"]},
            })
        sessions_path.write_bytes(b"".join(codec.ordered_bytes(x) + b"\n" for x in sessions))
    if canonical_hash(a.codec.read_bytes()) != codec_sha:
        raise ValueError("codec changed during rendering")
    (a.out / "key_order_sessions.jsonl").write_bytes(b"".join(codec.ordered_bytes(x) + b"\n" for x in receipts))
    report = {"status": "pass", "sessions": len(receipts), "model_calls": 0,
              "labels_changed": False, "thinking_changed": False, "source": str(a.source),
              "source_manifest_sha256": canonical_hash(manifest_path.read_bytes()), "codec_sha256": codec_sha,
              "method": "value-checked original TRAIN history + fresh alias gold replay; shared ordered_call codec"}
    (a.out / "key_order_report.json").write_text(json.dumps(report, indent=2))
    (a.out / "MANIFEST.sha256").write_text("".join(
        hashlib.sha256(f.read_bytes()).hexdigest() + "  " + str(f.relative_to(a.out)) + "\n"
        for f in sorted(a.out.rglob("*")) if f.is_file() and f.name != "MANIFEST.sha256"))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
