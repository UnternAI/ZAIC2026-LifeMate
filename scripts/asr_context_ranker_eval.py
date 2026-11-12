from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
from importlib import metadata
import platform
import json
import math
import os
from pathlib import Path
import random
import statistics
import time
import unicodedata

REPO = Path(__file__).resolve().parents[1]

SCHEMA_VERSION = 1
KS = (1, 5, 10, 20)
BOOTSTRAP_SEED = 1729
BOOTSTRAP_DRAWS = 2000
ARMS = tuple(f"{e}/{r}" for e in ("underthesea", "gliner") for r in ("baseline", "qwen", "bge"))


class GateError(ValueError):
    ...


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def safe_path(value):
    raw = Path(value)
    if any(p.casefold().endswith("_environment") for p in raw.parts):
        raise GateError("Environment paths are forbidden")
    path = raw.resolve()
    if any(p.casefold().endswith("_environment") for p in path.parts):
        raise GateError("Environment paths are forbidden")
    return path


def local_path(value):
    path = safe_path(value)
    if not path.is_relative_to(safe_path(LOCAL_ROOT)):
        raise GateError("Experiment files must remain under the local ignored output allowlist")
    return path


def sha(path):
    with safe_path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(safe_path(path).read_text(encoding="utf-8"))


def write_json(path, value):

    with local_path(path).open("x", encoding="utf-8") as stream:
        stream.write(canonical(value) + "\n")


def key(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def read_rows(path, split):
    return validate_rows([json.loads(line) for line in local_path(path).read_text(encoding="utf-8").splitlines() if line.strip()], split)


def validate_inventory(manifest, dev_rows):
    inventory = manifest["split_inventory"]
    for group in ("lineages", "domains", "template_families", "entities"):
        left, right = inventory["dev"][group], inventory["holdout"][group]
        normalized = (lambda s: key(s)) if group == "entities" else (lambda s: s)
        if set(map(normalized, left)) & set(map(normalized, right)):
            raise GateError(f"Cross-split {group} overlap")
    for field, group in (("lineage_id", "lineages"), ("domain", "domains"), ("template_family", "template_families")):
        if {r[field] for r in dev_rows} != set(inventory["dev"][group]):
            raise GateError(f"Dev {group} inventory differs from sealed manifest")


def tree_files(path):
    root = safe_path(path)
    if not root.is_dir():
        raise GateError(f"Missing asset directory: {root}")
    result = []
    for parent, dirs, files in os.walk(root, followlinks=False):
        for name in dirs:
            child = safe_path(Path(parent) / name)
            if (Path(parent) / name).is_symlink():
                raise GateError("Asset directory symlinks are forbidden")
        for name in files:
            child = safe_path(Path(parent) / name)
            if not child.is_relative_to(root):
                raise GateError("Asset symlink escapes pinned root")
            result.append(child)
    if not result:
        raise GateError("Empty model asset directory")
    return sorted(result)


def capture(paths, asset_dirs):
    versions = {}
    for package in ("torch", "transformers", "underthesea", "gliner", "tokenizers", "safetensors"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return dict(python=platform.python_version(), versions=versions, files={str(safe_path(p)): sha(p) for p in sorted(set(map(safe_path, paths)))},
        trees={str(safe_path(d)): {str(p): sha(p) for p in tree_files(d)} for d in asset_dirs})


def preflight(out):
    prepared = read_json(local_path(out) / "prepared.json")
    verify_snapshot(prepared["snapshot"])
    manifest = read_json(prepared["manifest_path"])
    require_review(manifest)
    budget = require_budget(prepared["budget_path"], prepared["config_path"])
    return prepared, manifest, read_json(prepared["config_path"]), budget


def case_metrics(row, pool_words, order, selected, *, counts=None, candidates=()):
    target, pool = set(map(key, row["targets"])), set(map(key, pool_words))
    order = list(map(key, order))
    chosen = set(map(key, selected))
    if len(order) != len(set(order)) or set(order) != pool or not chosen <= pool:
        raise GateError("Ranker changed, duplicated or omitted the fixed candidate pool")
    available = target & pool
    result = dict(case_id=row["case_id"], lineage_id=row["lineage_id"], domain=row["domain"],
        template_family=row["template_family"], variant=row["variant"], base_case_id=row["base_case_id"],
        evidence_status=row["evidence_status"], target_count=len(target), extracted_targets=len(available),
        pool_size=len(pool), over20=len(pool) > 20, selected_count=len(chosen), target_hits=len(target & chosen),
        distractors=len(chosen - target) if row["evidence_status"] != "ambiguous" else None,
        negative_fp=int(bool(chosen)) if row["evidence_status"] == "negative" else None,
        ambiguous_abstention=int(not chosen) if row["evidence_status"] == "ambiguous" else None,
        focus_miss_ranks=[order.index(t) + 1 for t in sorted(available - chosen)],
        recall={str(k): len(available & set(order[:k])) / len(available) if available else None for k in KS},
        pool_words=sorted(pool), selected=sorted(chosen), counts=counts or {})

    boundary = 0
    for target_phrase in target - pool:
        if any(target_phrase in phrase or phrase in target_phrase for phrase in pool):
            boundary += 1
    result["boundary_phrase_misses"] = boundary
    result["cap_affected_target_misses"] = len(target - pool) if (counts or {}).get("candidate_budget_exhausted") else 0
    result["grounding_violations"] = sum(c.reason == "eligible" and not c.text for c in candidates)
    spans = row.get("target_spans", [])
    def span_tuple(span):
        return tuple(span.get(k) for k in ("source", "turn", "field", "start", "end"))
    candidate_spans = {tuple(getattr(c, k) for k in ("source", "turn", "field", "start", "end"))
                       for c in candidates if c.reason == "eligible"}
    result["target_span_count"] = len(spans)
    result["exact_target_span_hits"] = sum(span_tuple(s) in candidate_spans for s in spans)
    return result


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def summarize(records):
    def basic(rows):
        positives = [r for r in rows if r["evidence_status"] == "positive"]
        negatives = [r for r in rows if r["negative_fp"] is not None]
        ambiguous = [r for r in rows if r["ambiguous_abstention"] is not None]
        relevant_rows = [r for r in rows if r["evidence_status"] != "ambiguous"]
        return dict(cases=len(rows), lineages=len({r["lineage_id"] for r in rows}),
            positive_cases=len(positives), negative_cases=len(negatives), ambiguous_cases=len(ambiguous),
            target_count=sum(r["target_count"] for r in positives),
            extraction_ceiling=ratio(sum(r["extracted_targets"] for r in positives), sum(r["target_count"] for r in positives)),
            span_extraction_recall=ratio(sum(r["exact_target_span_hits"] for r in positives), sum(r["target_span_count"] for r in positives)),
            focus_recall=ratio(sum(r["target_hits"] for r in positives), sum(r["target_count"] for r in positives)),
            conditional_recall={str(k): mean(r["recall"][str(k)] for r in positives) for k in KS},
            conditional_cases=sum(r["extracted_targets"] > 0 for r in positives),
            precision=ratio(sum(r["target_hits"] for r in relevant_rows), sum(r["selected_count"] for r in relevant_rows)),
            coverage=ratio(sum(r["selected_count"] > 0 for r in rows), len(rows)),
            distractors=sum(r["distractors"] for r in relevant_rows),
            negative_fp_rate=mean(r["negative_fp"] for r in negatives),
            ambiguous_abstention=mean(r["ambiguous_abstention"] for r in ambiguous),
            boundary_phrase_misses=sum(r["boundary_phrase_misses"] for r in rows),
            cap_affected_target_misses=sum(r["cap_affected_target_misses"] for r in rows))
    result = basic(records)
    def distribution(values):
        values = sorted(values)
        return dict(count=len(values),p50=statistics.median(values),p95=values[math.ceil(.95*len(values))-1],max=max(values)) if values else None
    result["runtime"] = dict(extraction_seconds=distribution([r["extraction_seconds"] for r in records if "extraction_seconds" in r]),
        selection_seconds=distribution([r["selection_seconds"] for r in records if "selection_seconds" in r]),
        tokens_per_candidate=distribution([n for r in records for n in (r.get("ranking_audit") or {}).get("token_counts",[])]),
        candidates_scored=sum((r.get("ranking_audit") or {}).get("candidates_scored",0) for r in records),
        truncated_cases=sum(bool((r.get("ranking_audit") or {}).get("truncated")) for r in records),
        process_ram_bytes=None,peak_vram_bytes=None,memory_status="not_measured_by_host_evaluator; requires M0/composed receipt")
    result["over20"] = basic([r for r in records if r["over20"]])
    for field in ("domain", "template_family"):
        groups = {group: basic([r for r in records if r[field] == group]) for group in sorted({r[field] for r in records})}
        for group, summary in groups.items():
            summary["over20"] = basic([r for r in records if r[field] == group and r["over20"]])
        result[field] = groups
        result[f"macro_{field}_recall20"] = mean(g["conditional_recall"]["20"] for g in groups.values())
        result[f"worst_{field}_recall20"] = min((g["conditional_recall"]["20"] for g in groups.values()
                                               if g["conditional_recall"]["20"] is not None), default=None)
    over_groups = defaultdict(list)
    for r in records:
        if r["over20"]:
            over_groups[r["domain"]].append(r)
    result["macro_domain_over20_recall20"] = mean(mean(r["recall"]["20"] for r in rows) for rows in over_groups.values())
    return result


def transfer_metrics(rows, records):
    by_row, by_result = {r["case_id"]: r for r in rows}, {r["case_id"]: r for r in records}
    equivalents, focus = [], []
    for row in rows:
        if row["case_id"] == row["base_case_id"]:
            continue
        base, transformed = by_result[row["base_case_id"]], by_result[row["case_id"]]
        base_row = by_row[row["base_case_id"]]
        mapping = {key(k): key(v) for k, v in row.get("identity_map", {}).items()}
        mapped = lambda phrases: {mapping.get(key(p), key(p)) for p in phrases}
        left_hashes, right_hashes = base.get("model_input_hashes"), transformed.get("model_input_hashes")
        actual_evidence = left_hashes is not None and right_hashes is not None
        if row["variant"] in EQUIVALENT:
            targets = set(map(key, base_row["targets"]))
            left_hits, right_hits = targets & set(base["selected"]), targets & mapped(transformed["selected"])
            equivalents.append(dict(case_id=row["case_id"], domain=row["domain"], target_count=len(targets),
                jointly_retained=len(left_hits & right_hits), base_hits=len(left_hits), transformed_hits=len(right_hits),
                lost=len(left_hits - right_hits), no_op=(left_hashes == right_hashes) if actual_evidence else None))
        elif row["variant"] == "focus":
            same_pool = set(base["pool_words"]) == mapped(transformed["pool_words"])
            changed_input = actual_evidence and left_hashes != right_hashes
            targets = set(map(key, row["targets"]))
            changed_targets = mapped(row["targets"]) != set(map(key, base_row["targets"]))
            qualified = same_pool and changed_input and changed_targets and bool(targets)
            focus.append(dict(case_id=row["case_id"], fixed_pool=same_pool, changed_input=changed_input,
                qualified=qualified, success=bool(qualified and targets <= set(transformed["selected"]) and
                    base["target_hits"] == base["target_count"] and set(base["selected"]) != mapped(transformed["selected"]))))
    denominator = sum(r["target_count"] for r in equivalents)
    meaningful = [r for r in equivalents if r["no_op"] is False]
    model_denominator = sum(r["target_count"] for r in meaningful)
    supported = sum(r["base_hits"] for r in meaningful)
    return dict(equivalent_cases=len(equivalents), target_count=denominator,
        mapped_target_retention=ratio(sum(r["jointly_retained"] for r in equivalents), denominator),
        equivalent_model_cases=len(meaningful), equivalent_model_target_count=model_denominator,
        equivalent_model_supported_targets=supported,
        model_mapped_target_retention=ratio(sum(r["jointly_retained"] for r in meaningful),model_denominator),
        equivalent_recall_drop=ratio(sum(r["base_hits"] - r["transformed_hits"] for r in meaningful), model_denominator) if supported else None,
        worst_domain_recall_drop=max((ratio(sum(r["base_hits"]-r["transformed_hits"] for r in meaningful if r["domain"] == d),
            sum(r["target_count"] for r in meaningful if r["domain"] == d)) for d in {r["domain"] for r in meaningful} if sum(r["target_count"] for r in meaningful if r["domain"] == d)), default=None),
        renderer_no_op_cases=sum(r["no_op"] is True for r in equivalents),
        unknown_actual_input_cases=sum(r["no_op"] is None for r in equivalents), focus_pairs=len(focus),
        fixed_pool_qualified_pairs=sum(r["qualified"] for r in focus),
        focus_switch_success=ratio(sum(r["success"] for r in focus), sum(r["qualified"] for r in focus)),
        equivalent_details=equivalents, focus_details=focus)


def paired_bootstrap(left, right, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):

    if {r["case_id"] for r in left} != {r["case_id"] for r in right}:
        raise GateError("Bootstrap comparisons must contain the same cases")
    right_map = {r["case_id"]: r for r in right}
    clusters = defaultdict(list)
    for a in left:
        b = right_map[a["case_id"]]
        if a["pool_words"] != b["pool_words"]:
            raise GateError("Paired comparison candidate pools differ")
        if a["over20"] and a["recall"]["20"] is not None:
            clusters[a["lineage_id"]].append((a["domain"], b["recall"]["20"] - a["recall"]["20"]))
    def statistic(names):
        groups = defaultdict(list)
        for name in names:
            for domain, delta in clusters[name]:
                groups[domain].append(delta)
        return mean(mean(v) for v in groups.values())
    names = sorted(clusters)
    strata = defaultdict(list)
    for name, values in clusters.items():
        domains = {domain for domain, _ in values}
        if len(domains) != 1:
            raise GateError("Lineage crosses domains")
        strata[next(iter(domains))].append(name)
    if len(names) < 2 or any(len(values) < 2 for values in strata.values()):
        return dict(status="inconclusive", clusters=len(names), delta=statistic(names), ci95=None, seed=seed, draws=draws)
    rng = random.Random(seed)
    samples = sorted(statistic([name for domain in sorted(strata) for name in rng.choices(
        sorted(strata[domain]), k=len(strata[domain]))]) for _ in range(draws))
    return dict(status="estimated", clusters=len(names), delta=statistic(names),
        ci95=[samples[int(.025 * (draws-1))], samples[int(.975 * (draws-1))]], seed=seed, draws=draws)


def fixed_gates(baseline, ranking, filtering, transfer, bootstrap, qualification):

    domains = set(baseline["domain"]) & set(ranking["domain"])
    deltas = [ranking["domain"][d]["over20"]["conditional_recall"]["20"] - baseline["domain"][d]["over20"]["conditional_recall"]["20"]
              for d in domains if ranking["domain"][d]["over20"]["conditional_recall"]["20"] is not None and
              baseline["domain"][d]["over20"]["conditional_recall"]["20"] is not None]
    ranking_ok = (bootstrap["delta"] is not None and bootstrap["delta"] >= .05 and
                  bool(bootstrap["ci95"]) and bootstrap["ci95"][0] > 0 and bool(deltas) and min(deltas) >= -.05)
    filter_ok = (filtering["focus_recall"] is not None and baseline["focus_recall"] is not None and
        filtering["focus_recall"] >= baseline["focus_recall"] and baseline["distractors"] > 0 and
        filtering["distractors"] <= .8 * baseline["distractors"] and filtering["negative_cases"] > 0 and
        filtering["negative_fp_rate"] <= .05 and filtering["coverage"] > 0)
    transfer_ok = (transfer["equivalent_cases"] > 0 and transfer["equivalent_recall_drop"] is not None and
                   transfer["equivalent_recall_drop"] <= .02)
    return dict(ranking="pass" if ranking_ok else "inconclusive" if not bootstrap["ci95"] or
                bootstrap["ci95"][0] <= 0 < bootstrap["ci95"][1] else "fail",
        filtering="pass" if filter_ok else "fail", equivalent_transfer="pass" if transfer_ok else
            "fail" if transfer["equivalent_recall_drop"] is not None else "inconclusive",
        benchmark_qualification=qualification, promotion="not_evaluated_requires_ASR_and_composed_pipeline")


def runtime_hardware(config):
    identity = dict(system=platform.system(),machine=platform.machine(),processor=platform.processor())
    if str(config.get("device","cpu")).startswith("cuda"):
        import torch
        identity["cuda_device_name"] = torch.cuda.get_device_name(torch.device(config["device"]))
    else:
        identity["cuda_device_name"] = None
    return identity


def runtime_objects(config, budget, needed_arms):
    if budget["hardware_identity"] != runtime_hardware(config):
        raise GateError("Measured baseline hardware differs from requested quality runtime")
    from modules.asr.model_hotwords import UndertheseaExtractor, GLiNERExtractor
    from modules.asr.context_ranker import QwenContextRanker, BGEContextRanker
    extractors, rankers = {}, {}
    for name in {arm.split("/")[0] for arm in needed_arms}:
        if name == "underthesea":
            extractors[name] = UndertheseaExtractor()
        else:
            values = config["extractors"]["gliner"]
            extractors[name] = GLiNERExtractor(**values)
    allocation = budget["measurement"]["ranker_allocation_seconds"]
    for name in {arm.split("/")[1] for arm in needed_arms} - {"baseline"}:
        values = dict(config[name])
        values.pop("model", None)
        common = {field: config[field] for field in ("device", "dtype", "max_pair_tokens", "batch_size", "seed")}
        common["max_score_seconds"] = allocation
        common.update(values)

        common["max_score_seconds"] = allocation
        rankers[name] = (QwenContextRanker if name == "qwen" else BGEContextRanker)(**common)
    return extractors, rankers


class CaseError(GateError):
    def __init__(self, case_id, arm, error):
        super().__init__(f"case={case_id} arm={arm}: {type(error).__name__}: {error}")
        self.case_id,self.arm,self.failure_type=case_id,arm,type(error).__name__


def contextual_call(call, case_id, arm):
    try:
        return call()
    except Exception as error:
        raise CaseError(case_id,arm,error) from error


def filtered_records(rows, records, threshold, cap):
    by_id = {r["case_id"]: r for r in rows}
    output = []
    for record in records:
        if record["scores"] is None:
            raise GateError("Filtering requires model scores")
        scores = {key(k): v for k, v in record["scores"].items()}
        selected = [word for word in record["order"] if scores[key(word)] >= threshold][:cap]
        measured = case_metrics(by_id[record["case_id"]], record["pool_words"], record["order"], selected,
            counts=record["counts"])
        for field in ("target_span_count","exact_target_span_hits","grounding_violations",
                      "boundary_phrase_misses","cap_affected_target_misses"):
            measured[field] = record[field]
        measured.update(rendered_input_hashes=record["rendered_input_hashes"],model_input_hashes=record.get("model_input_hashes"))
        output.append(measured)
    return output


def calibrate(rows, records, baseline, cap):

    scores = sorted({v for r in records for v in r["scores"].values()})
    if not scores:
        return dict(status="no_scores", threshold=None)
    thresholds = scores + [math.nextafter(scores[-1], math.inf)]
    baseline_summary = summarize(baseline)
    choices = []
    for threshold in thresholds:
        summary = summarize(filtered_records(rows, records, threshold, cap))
        if (summary["focus_recall"] is not None and baseline_summary["focus_recall"] is not None and
            summary["focus_recall"] >= baseline_summary["focus_recall"] and summary["negative_fp_rate"] is not None and
            summary["negative_fp_rate"] <= .05 and summary["coverage"] > 0):
            choices.append((summary["distractors"], -summary["focus_recall"], threshold, summary))
    if not choices:
        return dict(status="no_threshold_meets_recall_and_negative_guard", threshold=None, evaluated=len(thresholds))
    _, _, threshold, summary = min(choices, key=lambda c: c[:3])
    return dict(status="dev_calibrated", threshold=threshold, evaluated=len(thresholds), summary=summary)


def run_dev(out, *, object_factory=runtime_objects):
    out = local_path(out)
    prepared, manifest, config, budget = preflight(out)
    if (out / "HOLDOUT_STARTED.json").exists() or holdout_claim(prepared["holdout_sha256"]).exists():
        raise GateError("Dev selection is permanently closed after holdout starts")
    prepared_hash = sha(out / "prepared.json")
    def postcheck():
        verify_snapshot(prepared["snapshot"])
        if sha(out / "prepared.json") != prepared_hash:
            raise GateError("Prepared receipt changed during inference")
    return one_shot(out, "DEV", operation, postcheck,dict(cases=prepared["dev_cases"],arms=list(ARMS)))


def run_holdout(out, *, object_factory=runtime_objects):
    out = local_path(out)
    prepared, manifest, config, budget = preflight(out)
    frozen = read_json(out / "frozen.json")
    if (frozen["prepared_sha256"] != sha(out / "prepared.json") or frozen["dev_report_sha256"] != sha(out / "DEV_report.json") or
        frozen["dev_records_sha256"] != sha(out / "DEV_records.json") or frozen["snapshot"] != prepared["snapshot"]):
        raise GateError("Frozen dev recipe/evidence drift")
    frozen_hash = sha(out / "frozen.json")
    if frozen_hash != read_json(out / "FREEZE_COMPLETED.json")["frozen_sha256"]:
        raise GateError("Frozen recipe changed after sealing")
    planned = dict(cases=manifest["holdout"].get("case_count"),arms=None)
    def postcheck():
        verify_snapshot(frozen["snapshot"])
        if (sha(out / "prepared.json") != frozen["prepared_sha256"] or
            sha(out / "DEV_report.json") != frozen["dev_report_sha256"] or
            sha(out / "DEV_records.json") != frozen["dev_records_sha256"] or
            sha(out / "frozen.json") != frozen_hash or sha(manifest["holdout"]["path"]) != frozen["holdout_sha256"]):
            raise GateError("Post-inference recipe/holdout drift")
    return one_shot(out, "HOLDOUT", operation, postcheck,planned)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    for name in ("manifest", "config", "out"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--budget-receipt")
    for name in ("run-dev", "run-holdout"):
        sub.add_parser(name).add_argument("--out", required=True)
    p = sub.add_parser("freeze")
    for name in ("out", "ranking-arm", "filtering-arm"):
        p.add_argument("--"+name, required=True)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    try:
        if args.command == "prepare":
            result = prepare(args.manifest, args.config, args.out, args.budget_receipt)
        elif args.command == "run-dev":
            result = run_dev(args.out)
        elif args.command == "freeze":
            result = freeze(args.out, args.ranking_arm, args.filtering_arm)
        else:
            result = run_holdout(args.out)
        print(canonical(result))
    except (GateError, FileNotFoundError, KeyError) as error:
        parser.exit(2, f"BLOCKED: {error}\n")


if __name__ == "__main__":
    main()
