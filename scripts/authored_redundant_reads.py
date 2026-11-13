from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from authored_audit_digest import _obj, digest

ASK = "sys.ask_missing_info"


def rows_of(result) -> list[dict]:

    out: list[dict] = []

    def walk(node) -> None:
        if isinstance(node, dict):
            if "id" in node and len(node) > 1:
                out.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(result)
    return out


def redundant_reads(item: dict, kinds: dict[str, str]) -> list[dict]:
    label = _obj(item.get("label") or {})
    calls, results = label.get("tool_calls") or [], label.get("tool_results") or []
    seen: list = []
    for turn in _obj(item.get("history") or []):
        seen += [_obj(r) for r in turn.get("tool_results") or ()]
    flagged = []
    for i, call in enumerate(calls):
        result = results[i] if i < len(results) else None
        if call.get("name") == ASK or result is None:
            continue
        if kinds.get(call.get("name")) == "read":
            rows = rows_of(result)
            earlier = [r for s in seen for r in rows_of(s)]
            if rows and all(any(r == e for e in earlier) for r in rows):
                flagged.append({"step": i + 1, "tool": call.get("name"), "rows": len(rows)})
        seen.append(result)
    return flagged


def tool_kinds(export: Path) -> dict[str, str]:
    kinds: dict[str, str] = {}
    for path in export.glob("sft/*/synth_catalog.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        catalogs = data.values() if isinstance(data, dict) and "apps" not in data else [data]
        for catalog in catalogs:
            apps = catalog.get("apps") if isinstance(catalog, dict) else catalog
            for app in apps or ():
                for tool in (app or {}).get("tools") or ():
                    kinds[str(tool.get("name"))] = str(tool.get("kind"))
    return kinds


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--export", required=True, type=Path)
    ap.add_argument("--result-chars", type=int, default=3000)
    args = ap.parse_args(argv[1:])
    export = args.export.resolve()
    kinds = tool_kinds(export)
    if not kinds:
        print("no synth_catalog.json under the export's sft folder: tool kinds unknown", file=sys.stderr)
        return 2
    found, blocks, total = [], [], 0
    for path in sorted((export / "split").glob("*/*.jsonl")):
        if path.name.endswith(("_worlds.jsonl", "_asr_cache.jsonl")):
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            total += 1
            flagged = redundant_reads(item, kinds)
            if flagged:
                meta = _obj(item.get("_meta") or {})
                found.append({"id": item["id"], "family": meta.get("family"), "slot": meta.get("slot"), "flow": meta.get("flow"), "reads": flagged})
                note = "; ".join(f"call {f['step']} ({f['tool']}) returned only what an earlier call had already returned" for f in flagged)
                blocks.append(digest(item, args.result_chars, history_results=True) + f"\nflagged: {note}")
    out = export / "audit" / "redundant_reads.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    (export / "audit" / "redundant_reads.json").write_text(json.dumps(found, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"cases": total, "flagged": len(found), "digest": str(out), "ids": [f["id"] for f in found]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
