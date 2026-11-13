from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
RUN = 6


def _apps(catalog: dict | list) -> list[dict]:
    return list(catalog["apps"]) if isinstance(catalog, dict) else list(catalog)


def identifiers(apps: list[dict]) -> dict[str, set[str]]:

    out: dict[str, set[str]] = {k: set() for k in ("app", "tool", "param", "enum", "xref")}
    for app in apps:
        if app.get("id") == "sys":
            continue
        out["app"].add(str(app.get("id")))
        for tool in app.get("tools") or ():
            out["tool"].add(str(tool.get("name", "")).split(".", 1)[-1])
            for name, prop in ((tool.get("parameters") or {}).get("properties") or {}).items():
                out["param"].add(str(name))
                prop = prop or {}
                for v in prop.get("enum") or (prop.get("items") or {}).get("enum") or ():
                    out["enum"].add(str(v))
                if prop.get("x-ref"):
                    out["xref"].add(str(prop["x-ref"]).split(".", 1)[-1])
    return out


def descriptions(apps: list[dict]) -> list[str]:
    out = []
    for app in apps:
        if app.get("id") == "sys":
            continue
        out.append(str(app.get("description") or ""))
        for tool in app.get("tools") or ():
            out.append(str(tool.get("description") or ""))
            for prop in ((tool.get("parameters") or {}).get("properties") or {}).values():
                out.append(str((prop or {}).get("description") or ""))
    return [d for d in out if d.strip()]


def runs(text: str, n: int = RUN) -> set[tuple[str, ...]]:
    words = [w.lower() for w in WORD.findall(text)]
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def state_names(env_dir: Path) -> tuple[set[str], set[str]]:

    keys: set[str] = set()
    values: set[str] = set()

    def walk(node) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                keys.add(str(k))
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif isinstance(node, str) and len(node.split()) >= 3:
            values.add(" ".join(node.casefold().split()))

    for path in sorted(env_dir.glob("*/state.json")):
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        for app, data in state.items():
            if app != "_meta":
                walk(data)
    return keys, values


def pack_fields(version: Path) -> tuple[set[str], set[str]]:

    names: set[str] = set()
    values: set[str] = set()
    for path in sorted((version / "apps").glob("*.json")):
        app = json.loads(path.read_text(encoding="utf-8"))
        for coll in app.get("collections") or ():
            names.add(str(coll.get("name")))
            names |= {str(f.get("name")) for f in coll.get("fields") or ()}

    def walk(node) -> None:
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif isinstance(node, str) and len(node.split()) >= 3:
            values.add(" ".join(node.casefold().split()))

    for path in sorted((version / "worlds").glob("*.json")):
        walk((json.loads(path.read_text(encoding="utf-8")) or {}).get("entities"))
    return names, values


def latest_versions(root: Path) -> dict[str, Path]:
    out = {}
    for fam in sorted(p for p in (root / "packs").iterdir() if p.is_dir()):
        vs = sorted((v for v in fam.iterdir() if v.is_dir() and v.name[1:].isdigit()), key=lambda v: int(v.name[1:]))
        if vs and (vs[-1] / "apps").is_dir():
            out[fam.name] = vs[-1]
    return out


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
