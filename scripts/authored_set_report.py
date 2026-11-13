from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from modules.datagen.checks.episode.neardup import near_dup_rate
from modules.datagen.sources.asr import authored as asr
from modules.datagen.sources.authored import lints
from modules.datagen.sources.authored import tables
from modules.datagen.sources.authored.pack import AuthoredPack

NEAR_DUP_THRESHOLD = 0.6
NEAR_DUP_RATE_MAX = 0.05
INFORMATIONAL = frozenset({"too_few"})


def latest_packs(root: Path) -> dict[str, Path]:

    out = {}
    for family in sorted(p for p in (root / "packs").iterdir() if p.is_dir()):
        versions = sorted(
            (v for v in family.iterdir() if v.is_dir() and v.name[1:].isdigit()),
            key=lambda v: int(v.name[1:]),
        )
        if versions:
            out[family.name] = versions[-1]
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv[1:])
    root = args.root.resolve()
    report = build(root)
    out = args.out or root / "set_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "families": len(report["families"]), "stages": report["stages"], "issues": len(report["issues"]), "report": str(out)}))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
