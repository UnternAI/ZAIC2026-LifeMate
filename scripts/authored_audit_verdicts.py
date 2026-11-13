from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from authored_audit_chunks import audit_sha, validate_binding


def result_of(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc = doc.get("result", doc) if isinstance(doc, dict) else doc
    if isinstance(doc, str):
        doc = json.loads(doc)
    if not isinstance(doc, dict) or not isinstance(doc.get("results"), list):
        raise SystemExit(f"{path}: no workflow result with a `results` list")
    return doc


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--result", required=True, type=Path)
    ap.add_argument("--export", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--override", action="append", default=[], help="<case id>=<evidence file>")
    ap.add_argument("--audit-dir", type=Path, help="external digest directory for a frozen export")
    args = ap.parse_args(argv[1:])
    audit = args.audit_dir.resolve() if args.audit_dir else args.export.resolve() / "audit"
    validate_binding(args.export.resolve(), audit)
    results = result_of(args.result)["results"]
    known = json.loads((audit / "all_cases.json").read_text(encoding="utf-8"))
    ids = [r["id"] for r in results]
    twice = sorted(i for i, n in Counter(ids).items() if n > 1)
    unknown = sorted(set(ids) - set(known))
    if twice or unknown:
        raise SystemExit(f"verdicts given twice: {twice[:5]}; ids not in this export: {unknown[:5]}")
    for row in results:
        if row.get("sha") != known[row["id"]] or row.get("verdict") not in {"ok", "reject", "unsure"}:
            raise SystemExit(f"{row['id']}: missing/stale audit binding or invalid verdict")
        if not isinstance(row.get("audit_text"), str) or audit_sha(row["audit_text"]) != row["sha"]:
            raise SystemExit(f"{row['id']}: audited payload does not match binding")
    for spec in args.override:
        cid, _, file = spec.partition("=")
        row = next((r for r in results if r["id"] == cid), None)
        if row is None or row["verdict"] == "ok":
            raise SystemExit(f"--override {cid}: not a flagged case of this result")
        row["override"] = {"from": {k: row[k] for k in ("verdict", "category", "reason")}, "evidence": Path(file).read_text(encoding="utf-8").strip()}
        row.update(verdict="ok", category="none", reason="")
    final = [{k: r[k] for k in ("id", "sha", "audit_text", "verdict", "category", "reason")} for r in results]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".jsonl").write_text(json.dumps({"type": "result", "result": {"results": final}}, ensure_ascii=False) + "\n", encoding="utf-8")
    args.out.with_suffix(".json").write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    counts = Counter(r["verdict"] for r in final)
    print(json.dumps({
        "cases": len(final), "counts": dict(counts), "cleared_by_adjudicators": sum(1 for r in results if r.get("cleared") and r["verdict"] == "ok" and not r.get("override")),
        "overrides": sum(1 for r in results if r.get("override")), "journal": str(args.out.with_suffix(".jsonl")),
        "flagged": [{"id": r["id"], "verdict": r["verdict"], "category": r["category"], "reason": r["reason"]} for r in final if r["verdict"] != "ok"],
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
