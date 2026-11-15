from __future__ import annotations

import argparse
import gzip
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

MARKERS = ("note for the solution writer only",)


def hint_texts(tree: Path) -> dict[str, str]:

    root = tree / "modules" / "datagen" / "agents" / "prompts" / "switch"
    if not root.is_dir():
        raise SystemExit(f"no hint folder under {tree}: is --tree a checkout of the team's main?")
    out = {}
    for p in sorted(root.rglob("*.md")):
        t = p.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
        if len(t) >= 40:
            out[str(p.relative_to(root))] = t
    return out


def needles(hints: dict[str, str]) -> list[tuple[str, str, str]]:

    seen, out = set(), []
    for name, t in hints.items():
        body = [ln for ln in t.split("\n") if ln.strip() and not ln.startswith("#")]
        parts = [("whole", t)]
        if body and len(body[0]) >= 60:
            parts.append(("head", body[0][:60]))
        if body and len(body[-1]) >= 60:
            parts.append(("tail", body[-1][-60:]))
        for kind, s in parts:
            if s not in seen:
                seen.add(s)
                out.append((kind, name, s))
    return out


def scan(spec: str, look: list[tuple[str, str, str]], show: int) -> tuple[int, int, Counter, list[str]]:
    rows = hit_rows = 0
    by: Counter = Counter()
    shown: list[str] = []
    for line in lines_of(spec):
        if not line.strip():
            continue
        r = json.loads(line)
        rows += 1
        hits = set()
        for i, seg in enumerate(r.get("segments") or []):
            text, flag = seg[0], seg[1]
            where = "trained" if flag else "prompt"
            low = text.lower()
            for m in MARKERS:
                if m in low:
                    hits.add((where, "marker", m))
            for kind, name, s in look:
                if s in text:
                    hits.add((where, kind, name))
        if hits:
            hit_rows += 1
            for h in hits:
                by[h] += 1
            if len(shown) < show:
                shown.append(f"{r.get('key') or r.get('id')}: {sorted(hits)[:4]}")
    return rows, hit_rows, by, shown


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rows", nargs="*")
    ap.add_argument("--tree", default=TREE, help="checkout of the team's main that holds the hint files")
    ap.add_argument("--meta", help="build_meta.json of the packet: its hint version is printed")
    ap.add_argument("--show", type=int, default=5)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    tree = Path(a.tree)
    if a.selftest:
        selftest(tree)
        return 0
    if not a.rows:
        ap.error("give at least one rows file")
    if a.meta:
        m = json.loads(Path(a.meta).read_text(encoding="utf-8"))
        print(f"packet hint version: {m.get('hint_version')} (switch {m.get('switch', {}).get('version')})")
    look = needles(hint_texts(tree))
    bad = 0
    for spec in a.rows:
        rows, hit, by, shown = scan(spec, look, a.show)
        print(f"{spec}: {rows} rows, {hit} with a teacher hint left")
        for (where, kind, name), n in by.most_common(12):
            print(f"   {n:6d}  {where:8s} {kind:6s} {name}")
        for s in shown:
            print(f"   e.g. {s[:300]}")
        bad += hit
    print("FAIL: teacher hint text in training rows" if bad else "ok: no teacher hint text in any row")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
