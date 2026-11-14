from __future__ import annotations

import argparse
import collections
import glob
import json
import re
import os
import tempfile
import sys
from pathlib import Path


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def split_ids(export: Path) -> set[str]:
    out = set()
    for f in glob.glob(str(export / "split" / "*" / "*.jsonl")):
        if f.endswith(("_asr_cache.jsonl", "_worlds.jsonl")):
            continue
        out |= {json.loads(l)["id"] for l in open(f, encoding="utf-8") if l.strip()}

    if not out and (export / "synth.jsonl").is_file():
        out = {r["id"] for r in load_jsonl(export / "synth.jsonl")}
    return out


def _verdicts(argv: list[str], destinations: dict[str, Path] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("package", type=Path)
    ap.add_argument("--verdicts", type=Path, nargs="+", required=True)
    ap.add_argument("--gates", type=Path)
    ap.add_argument("--inherit", type=Path)
    ap.add_argument("--also-ok", type=Path, nargs="*", default=[])
    ap.add_argument("--veto", type=Path, nargs="*", default=[], help="verdict files whose NON-ok rows remove a session; an id absent from them is not affected")
    ap.add_argument("--full-ids", type=Path, help="with --inherit: ids judged in mode both (variants without a seed-0 sibling)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv[1:])
    sessions = load_jsonl(a.package / "synth.jsonl")
    verdicts: dict[str, dict] = {}
    for p in a.verdicts:
        if p.is_file():
            for r in load_jsonl(p):
                verdicts[r["id"]] = r
    gated = set(a.gates.read_text(encoding="utf-8").split()) if a.gates and a.gates.is_file() else set()
    also = []
    for p in a.also_ok:
        also.append((p, {r["id"]: r for r in load_jsonl(p)}))
    vetoes = [(p, {r["id"]: r for r in load_jsonl(p)}) for p in a.veto]
    full = set(a.full_ids.read_text(encoding="utf-8").split()) if a.full_ids and a.full_ids.is_file() else set()
    sibling: dict[tuple, dict] = {}
    if a.inherit:
        final: dict[str, dict] = {}
        base = load_jsonl(a.inherit / "synth.jsonl")
        for exp in {r["_meta"]["export"] for r in base}:
            f = Path(exp) / "reports" / "audit_verdicts.jsonl"
            if f.is_file():
                final.update({r["id"]: r for r in load_jsonl(f)})
        for r in base:
            m = r["_meta"]
            sibling[(m.get("family"), m.get("slot"))] = final.get(r["id"]) or {"verdict": "unjudged", "id": r["id"]}
    by_export: dict[str, list[dict]] = collections.defaultdict(list)
    for r in sessions:
        by_export[r["_meta"].get("export") or str(a.package)].append(r)
    report = {}
    for exp, rows in sorted(by_export.items()):
        export = Path(exp)
        lines, missing = [], 0
        for r in rows:
            i, m = r["id"], r["_meta"]
            v = verdicts.get(i)
            if v is None:
                missing += 1
                continue
            row = {"id": i, "verdict": v["verdict"], "category": v.get("category") or "none", "reason": v.get("reason") or "",
                   "votes": v.get("votes"), "adjudicated": v.get("adjudicated"), "set": m.get("set"), "file": v.get("file")}
            if i in gated:
                row.update(verdict="reject", category="habit_gate", reason="code gate on the label (ops/habit_gates_label.py); model verdict: " + v["verdict"])
            if row["verdict"] == "ok":
                for p, table in also:
                    o = table.get(i)
                    if o is None or o.get("verdict") != "ok":
                        row.update(verdict=(o or {}).get("verdict") or "reject", category=(o or {}).get("category") or "not_judged_elsewhere",
                                   reason=f"{p.name}: " + ((o or {}).get("reason") or "no verdict there"))
                        break
            if row["verdict"] == "ok":
                for p, table in vetoes:
                    o = table.get(i)
                    if o is not None and o.get("verdict") != "ok":
                        row.update(verdict=o.get("verdict") or "reject", category=o.get("category") or "veto", reason=f"{p.name}: " + (o.get("reason") or ""))
                        break
            if row["verdict"] == "ok" and a.inherit:
                s = sibling.get((m.get("family"), m.get("slot")))
                if s is not None and s.get("verdict") != "ok":
                    row.update(verdict="reject", category="label_of_seed0_" + str(s.get("category") or s.get("verdict")),
                               reason=f"the seed-0 session of this slot ({s.get('id')}) is not ok: {s.get('verdict')}")
                elif s is None and i not in full:
                    row.update(verdict="unsure", category="no_seed0_sibling", reason="speech-only verdict and no seed-0 session of this slot")
            lines.append(row)
        in_pkg = {r["id"] for r in rows}
        left_out = sorted(split_ids(export) - in_pkg)
        for i in left_out:
            lines.append({"id": i, "verdict": "reject", "category": "not_in_package", "reason": "left out before the audit (see the export's keep / dropped files)",
                          "votes": None, "adjudicated": None, "set": rows[0]["_meta"].get("set"), "file": None})
        c = collections.Counter(l["verdict"] for l in lines)
        report[exp] = {"sessions_in_package": len(rows), "judged": len(rows) - missing, "unjudged": missing, "left_out": len(left_out), **dict(c),
                       "categories": dict(collections.Counter(l["category"] for l in lines if l["verdict"] != "ok"))}
        if a.dry_run:
            continue
        out = (destinations or {}).get(exp, export) / "reports"
        out.mkdir(parents=True, exist_ok=True)
        f = out / "audit_verdicts.jsonl"
        for row in lines:
            AuditVerdict.model_validate(row)
        marker = Path(str(f) + ".partial")
        _atomic_text(marker, f"{missing} sessions of the package have no verdict yet\n" if missing else "verdict materialization in progress\n")
        _atomic_text(f, "".join(json.dumps(l, ensure_ascii=False) + "\n" for l in lines))
        _atomic_text(Path(str(f) + ".exclusions.tsv"),
            "".join("\t".join([l["id"], l["verdict"], l["category"], re.sub(r"[\t\r\n]+", " ", l["reason"])]) + "\n" for l in lines if l["verdict"] != "ok"),
            )
        marker = Path(str(f) + ".partial")
        if missing:
            _atomic_text(marker, f"{missing} sessions of the package have no verdict yet\n")
        elif marker.exists():
            marker.unlink()
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


from contextlib import redirect_stdout
from io import StringIO
from modules.datagen.contracts.authored_batch import AuditVerdict


def verdicts(package: Path, audit_files: list[Path], *, gates: Path | None = None,
             inherit: Path | None = None, also_ok: list[Path] = (), veto: list[Path] = (),
             full_ids: Path | None = None,
             destinations: dict[str, Path] | None = None) -> dict[str, dict]:

    args = ['verdicts', str(package), '--verdicts', *map(str, audit_files)]
    for flag, value in (('--gates', gates), ('--inherit', inherit), ('--full-ids', full_ids)):
        if value:
            args += [flag, str(value)]
    for flag, paths in (('--also-ok', also_ok), ('--veto', veto)):
        if paths:
            args += [flag, *map(str, paths)]
    output = StringIO()
    with redirect_stdout(output):
        _verdicts(args, destinations)
    report = json.loads(output.getvalue())
    for exp in report:
        p = (destinations or {}).get(exp, Path(exp)) / 'reports/audit_verdicts.jsonl'
        for row in load_jsonl(p):
            AuditVerdict.model_validate(row)
    return report


def _atomic_text(path: Path, text: str) -> None:
    handle, temp = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(handle, 'w', encoding='utf-8') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)
