from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def journal_results(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        r = d.get("result")
        if isinstance(r, str):
            try:
                r = json.loads(r)
            except ValueError:
                continue
        if isinstance(r, dict) and isinstance(r.get("results"), list):
            out += [x for x in r["results"] if isinstance(x, dict) and x.get("id") and x.get("verdict")]
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--export", required=True, type=Path)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--journal", nargs="*", type=Path, default=[])
    ap.add_argument("--keep-unsure", action="store_true")
    args = ap.parse_args(argv[1:])
    audit = args.export.resolve() / "audit"
    shas = json.loads((audit / "all_cases.json").read_text(encoding="utf-8"))
    cache: dict[str, dict] = {}
    if args.cache.is_file():
        for line in args.cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                cache[row["sha"]] = row
    new = 0
    for path in args.journal:
        for r in journal_results(path):
            sha = shas.get(r["id"])
            if sha is None:
                continue
            cache[sha] = {"sha": sha, "id": r["id"], "verdict": r["verdict"], "category": r.get("category") or "", "reason": r.get("reason") or ""}
            new += 1
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    args.cache.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in cache.values()), encoding="utf-8")
    counts: Counter[str] = Counter()
    lines = ["# case id\tverdict\tcategory\treason"]
    for cid, sha in sorted(shas.items()):
        row = cache.get(sha)
        verdict = row["verdict"] if row else "not_judged"
        counts[verdict] += 1
        if verdict == "reject" or (verdict == "unsure" and not args.keep_unsure):
            lines.append("\t".join([cid, verdict, row["category"], " ".join(row["reason"].split())]))
    out = audit / "audit_exclusions.tsv"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(shas), "verdicts_read": new, "counts": dict(counts), "excluded": len(lines) - 1, "exclusions": str(out)}))
    return 1 if counts["not_judged"] else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
