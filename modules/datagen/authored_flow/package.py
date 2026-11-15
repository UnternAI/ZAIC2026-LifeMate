from __future__ import annotations

import collections
import glob
import json
import os
import sqlite3
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[3]


def ids_of(path: Path) -> set[str]:
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.add(line.split("\t")[0])
    return out


import argparse
import hashlib
import shutil
WIDTH = 1200


def fold(text: str) -> str:
    lines = []
    for line in text.split("\n"):
        first = True
        while len(line) > WIDTH:
            cut = max(line.rfind(", ", 0, WIDTH), line.rfind(" ", 0, WIDTH))
            cut = cut + 1 if cut > WIDTH // 2 else WIDTH
            lines.append(("" if first else "      ~ ") + line[:cut])
            line, first = line[cut:], False
        lines.append(("" if first else "      ~ ") + line)
    return "\n".join(lines)


def params_line(tool: dict) -> str:
    props = (tool.get("parameters") or {}).get("properties") or {}
    req = set((tool.get("parameters") or {}).get("required") or [])
    parts = []
    for k, v in props.items():
        enum = v.get("enum") or (v.get("items") or {}).get("enum")
        parts.append(k + ("*" if k in req else "") + (f" (one of {', '.join(map(str, enum))})" if enum else ""))
    return f"{tool['name']}({', '.join(parts)})"


def _filter_ids_of(p: Path) -> set[str]:
    return {l.split("\t")[0].strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")}


from modules.datagen.contracts.authored_batch import PackageReport, SetSpec


def package(sets: list[SetSpec], out: Path, *, org_catalog: Path | None = None) -> PackageReport:
    if not sets:
        raise ValueError('package needs at least one set')
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'package destination must be empty: {out}')
    args = ['package', '--out', str(out)]
    for spec in sets:
        args += ['--kind', f'{spec.name}={spec.kind}',
                 f'{spec.name}={spec.export}' + (f':{spec.ids_file}' if spec.ids_file else '')]
    _build(args, org_catalog)
    return PackageReport.model_validate_json((out / 'build_report.json').read_bytes())


def filter_package(src: Path, out: Path, *, ids: list[Path] = (), verdicts: list[Path] = (),
                   drop_ids: list[Path] = (), split_tsv: Path | None = None,
                   split: str = 'train') -> dict:
    args = ['filter', str(src), str(out)]
    for flag, paths in (('--ids', ids), ('--verdicts', verdicts), ('--drop-ids', drop_ids)):
        if paths:
            args += [flag, *map(str, paths)]
    if split_tsv:
        args += ['--split-tsv', str(split_tsv), '--split', split]
    if _filter(args):
        raise ValueError('filter destination is not empty')
    return json.loads((out / 'filter_report.json').read_bytes())
