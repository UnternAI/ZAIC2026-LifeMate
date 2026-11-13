from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _require(value, message):
    if not value:
        raise ValueError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def validate_recovered_inputs(spec, evidence=None, *, snapshot=None):

    _require(spec.get("input_format", "gen2") == "gen2", "recovered manifest requires Gen2 input format")
    hashes = {}

    def read(path):
        p = Path(path).resolve()
        data = evidence.read(p) if evidence is not None else p.read_bytes()
        hashes[str(p)] = _sha(data)
        return data

    def obj(path):
        return json.loads(read(path))

    def pinned(record):
        _require(isinstance(record, dict) and isinstance(record.get("path"), str), "invalid recovered source proof")
        data = read(record["path"])
        _require(_sha(data) == record.get("sha256"), f"recovered source changed: {record['path']}")
        return data

    manifest_path = Path(spec["recovered_evidence_manifest"]).resolve()
    if snapshot is not None:
        _require(Path(snapshot).resolve() == manifest_path.parent / "snapshot.json", "recovery shard cannot be cloned/reset under another dispatch root")
    _require(Path(spec["audit_dir"]).resolve() == manifest_path.parent / "audit" and Path(spec["args"]).resolve() == manifest_path.parent / "chunks/args.json", "recovery dispatch paths differ from assigned shard")
    manifest = json.loads(pinned({"path": str(manifest_path), "sha256": spec.get("recovered_evidence_manifest_sha256")}))
    _require(manifest.get("schema") == "authored_recovered_full_original_manifest.v1", "unknown recovered manifest schema")
    intake = json.loads(pinned(manifest["intake"]))
    all_ids = [m["case_id"] for m in intake["case_membership"]]
    _require(len(all_ids) == len(set(all_ids)) == intake["case_count"] == 53, "recovery requires exact53 unique membership")
    membership = {m["case_id"]: m for m in intake["case_membership"]}
    export = Path(spec["export"]).resolve()
    _require(str(export) == manifest["source_export"] == intake["source_export"], "recovered export identity changed")
    _require(manifest["source_export_sha256"] == intake["source_file_hashes"], "recovered export hashes changed")
    for rel, digest in intake["source_file_hashes"].items():
        _require(Path(rel).is_absolute() is False and ".." not in Path(rel).parts, "invalid source relative path")
        pinned({"path": str(export / rel), "sha256": digest})
    pinned(intake["delivery"])
    bound = {Path(v["path"]).name: json.loads(pinned(v)) for v in intake["bound_files"].values() if Path(v["path"]).suffix == ".json"}
    prior = bound["result.json"]
    for rec in intake["bound_files"].values():
        pinned(rec)
    pinned(intake["original_universe"])
    protocol = pinned(manifest["protocol"])
    _require(Path(manifest["protocol"]["path"]).resolve() == manifest_path.parent / "protocol.js", "recovery protocol path mismatch")
    allocation = json.loads(pinned(manifest["global_allocation"]))
    _require(spec.get("global_allocation") == manifest["global_allocation"]["path"] and spec.get("global_allocation_sha256") == manifest["global_allocation"]["sha256"], "recovery allocation binding mismatch")
    basis = json.loads(pinned(allocation["reservation_basis"]))
    for receipt in basis["prior_receipt_inventory"]:
        pinned(receipt)
    allocations = allocation["allocations"]
    flat = [cid for a in allocations for cid in a["case_ids"]]
    _require(len(flat) == len(set(flat)) and set(flat) == set(all_ids), "global recovery allocation missing/repeated case")
    _require(all(type(a["max_new_calls"]) is int and a["max_new_calls"] == 4 + 4 * len(a["case_ids"]) for a in allocations), "invalid finite shard ceiling")
    total = sum(a["max_new_calls"] for a in allocations)
    charged = basis["charged_prior_source_calls"]
    _require(allocation["charged_prior_source_calls"] == charged and allocation["reserved_new_call_ceiling"] == total and allocation["cumulative_request_ceiling"] == charged + total <= basis["inherited_request_ceiling"], "recovery exceeds original shared reservation")
    chosen = [a for a in allocations if a["shard"] == spec.get("budget_allocation_id")]
    _require(len(chosen) == 1 and chosen[0] == manifest["allocation"], "missing unique shard allocation")
    ids = manifest["case_ids"]
    _require(ids == chosen[0]["case_ids"] and len(ids) == len(set(ids)) == spec["cases"], "recovery shard membership differs")
    _require(spec.get("prior_calls") == charged and spec.get("max_calls") == charged + chosen[0]["max_new_calls"] and spec.get("global_request_ceiling") == charged + total, "recovery shard resets/expands request allowance")
    source_cases_path = next(export.glob("split/*/*gen2.jsonl"))
    source_cases = {r["id"]: r for r in map(json.loads, read(source_cases_path).splitlines())}
    plan_shards = {}
    for part in allocations:
        for case_id in part["case_ids"]:
            plan_id = source_cases[case_id]["_meta"]["plan_id"]
            _require(plan_shards.setdefault(plan_id, part["shard"]) == part["shard"], "eligible same-plan/twin cohort split across shards")
    sessions = {r["id"]: r for r in map(json.loads, read(export / "sft/asr/sessions.jsonl").splitlines())}
    meta = list(map(json.loads, read(export / "rows/rows_meta.jsonl").splitlines()))
    rowbytes = {name: read(export / "rows" / name).splitlines(keepends=True) for name in ("sft.jsonl", "sft_masked.jsonl", "sft_rc2.jsonl")}
    args = obj(spec["args"])
    payloads = {}
    for file in args["files"]:
        _require(not set(file["payloads"]) & set(payloads), "duplicate recovered payload id")
        payloads.update(file["payloads"])
    _require(set(payloads) == set(ids), "recovered payload coverage differs")
    seen = set()
    for ep in manifest["cases"]:
        item = json.loads(pinned(ep))
        cid = item["case_id"]
        _require(cid in ids and cid not in seen, "repeated/unknown recovered case")
        seen.add(cid)
        m = membership[cid]
        _require(item["prior"] == m and m["prior_verdict"] == "unsure" and m["prior_category"] == "truncated", "recovery not authorized by truncated-only intake")
        old = prior
        for part in m["source_result_json_pointer"].strip("/").split("/"):
            old = old[int(part)] if isinstance(old, list) else old[part]
        _require(old["id"] == cid and old["verdict"] == "unsure" and old["category"] == "truncated", "original verdict not unsure/truncated")
        _require(old.get("sha") == m["bound_case_sha256"] and old.get("standing") and all(s.get("flag", {}).get("category") == "truncated" for s in old["standing"]), "prior case hash differs or has a non-truncation standing flag")
        pinned({"path": m["partition_result_path"], "sha256": m["partition_result_sha256"]})
        pinned({"path": m["partition_snapshot_path"], "sha256": m["partition_snapshot_sha256"]})
        case = json.loads(pinned(item["original_reference"]))
        session = json.loads(pinned(item["original_accepted_session"]))
        _require(case == source_cases[cid] and session == sessions[cid], "recovered case/session differs from unchanged export")
        plan = json.loads(pinned(item["source_run_frozen_plan"]))
        run = Path(item["source_run"])
        runs = [r for r in plan["sets"]["main"]["runs"] if Path(r["path"]) == run]
        _require(len(runs) == 1, "recovered run lacks unique prior export pin")
        for path, digest in item["source_run_files_sha256"].items():
            _require(runs[0]["inputs"].get(str(Path(path).relative_to(run))) == digest, "original source pin changed")
            pinned({"path": path, "sha256": digest})
        rollbytes = pinned(item["original_rollout"])
        roll = json.loads(rollbytes)
        a = item["original_attempt"]
        _require(_sha(rollbytes) == a["rollout_sha"] and read(run / "blobs" / a["rollout_sha"][:2] / a["rollout_sha"]) == rollbytes, "rollout not original content-addressed bytes")
        _require(roll["case_id"] == cid and roll["attempt_id"] == a["attempt_id"] and roll["env_calls"] == session["label"]["tool_calls"], "original accepted calls differ")
        for mr in item["rows_meta"]:
            index = mr["source_zero_based_line"]
            _require({k: v for k, v in mr.items() if k != "source_zero_based_line"} == meta[index] and meta[index]["case_id"] == cid and meta[index]["attempt_id"] == a["attempt_id"], "row/attempt lineage differs")
        indexes = [r["source_zero_based_line"] for r in item["rows_meta"]]
        _require(indexes == [i for i, r in enumerate(meta) if r["case_id"] == cid], "missing/repeated original training rows")
        for name, rec in item["original_rows"].items():
            _require(pinned(rec) == b"".join(rowbytes[name][i] for i in indexes), "training/thinking bytes changed")
        text = pinned(item["audit_payload"]).decode()
        _require(text == payloads[cid], "frozen payload differs from recovered source evidence")
        lines = text.splitlines()
        _require(len(lines) == 3 and lines[0] == "### " + cid + " | recovered complete original evidence" and "speech as the assistant reads it:" in lines[1], "invalid recovered payload framing")
        data = json.loads(lines[2])
        _require(data["case_id"] == cid and data["format"] == "authored_recovered_full_original_v1", "recovered payload identity differs")
        reference = {"audio_text": case.get("audio_text"), "context": case["context"], "history": case.get("history", []), "label": case["label"]}
        accepted = {"audio_text": session.get("audio_text"), "context": session["context"], "history": session.get("history", []), "label": session["label"]}
        _require(data["original_reference"] == reference and data["accepted_episode"] == accepted and data["lineage"] == case["_meta"], "full original labels/history altered or cut")
        turns = [{k: t.get(k) for k in ("round", "call", "result", "finish_reason", "request_sha256", "capture_sha1", "served_model")} for t in roll["turns"]]
        _require(data["actual_solver_decisions"] == turns, "original solver calls/results altered")
        visible = data["actual_solver_visible"]
        expected_tools = {name for app in session["context"]["installed_apps"].values() for name in app["tools"]}
        _require(len(visible["requests"]) == len(roll["captures"]) == len(roll["turns"]) > 0, "missing original request capture")
        previous = []
        used_catalogs = set()
        for req, cap, turn in zip(visible["requests"], roll["captures"], roll["turns"]):
            prefix = req["copy_previous_messages_prefix"]
            _require(type(prefix) is int and 0 <= prefix <= len(previous), "invalid request delta prefix")
            messages = previous[:prefix] + req["messages_append"]
            tools = visible["tool_catalogs"][req["tools_sha256"]]
            _require(_sha(_compact(tools).encode()) == req["tools_sha256"], "recovered catalog hash differs")
            _require(messages == cap["messages"] and tools == cap["tools"] and req["prompt_sha1"] == cap["prompt_sha1"] == turn["capture_sha1"] and req["round"] == cap["round"] == turn["round"], "claimed solver-visible input differs from original capture")
            _require({t["function"]["name"] for t in tools} - {"sys.ask_missing_info"} == expected_tools, "incomplete all-installed-app catalog")
            _require(all(t["function"].get("description") and isinstance(t["function"].get("parameters"), dict) for t in tools), "name-only catalog lacks description/schema")
            used_catalogs.add(req["tools_sha256"])
            previous = messages
        _require(used_catalogs == set(visible["tool_catalogs"]), "uncaptured catalog injected as solver-visible")
        _require(item["reference_labels_and_final_state_solver_visible"] is False, "hidden evidence mislabeled visible")
    _require(seen == set(ids), "missing recovered original case evidence")
    return {"validated": True, "cases": len(ids), "new_call_ceiling": chosen[0]["max_new_calls"], "global_new_call_ceiling": total, "protocol_sha256": _sha(protocol), "evidence_sha256": hashes}
