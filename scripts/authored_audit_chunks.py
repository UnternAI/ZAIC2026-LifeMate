from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ID_HEAD = "lmgen-c2-"


CALL_LINE = re.compile(r"(?m)^\s+(?:\d+\.|call) ([A-Za-z0-9_.]+)\(")


def tool_lines(item: dict, tools: dict[str, dict], block: str = "") -> list[str]:

    names = []
    for turn in item.get("history") or ():
        names += [c.get("name") for c in turn.get("tool_calls") or ()]
    names += [c.get("name") for c in (item.get("label") or {}).get("tool_calls") or ()]
    names += CALL_LINE.findall(block)
    out = []
    for name in dict.fromkeys(n for n in names if n in tools):
        params = tools[name].get("parameters") or {}
        required = set(params.get("required") or ())
        shown = ", ".join(
            f"{k}{'*' if k in required else ''}" + (f" (one of {', '.join(map(str, v['enum']))})" if v.get("enum") else "")
            for k, v in (params.get("properties") or {}).items()
        )
        out.append(f"  {name}({shown})")
    return (["parameters of the tools called (* = required; a tool has no other parameter):"] + out) if out else []


def speech_lines(item: dict) -> list[str]:
    lines, k = ["speech as the assistant reads it:"], 0
    for turn in item.get("history") or ():
        if turn.get("role") == "user":
            k += 1
            lines.append(f"  earlier user turn {k}:")
            lines += ["    " + x for x in str(turn.get("asr_text") or "").splitlines()]
    lines.append("  the request:")
    return lines + ["    " + x for x in str(item["asr_text"]).splitlines()]


def cases_of(export: Path, index_path: Path | None = None, speech: bool = True) -> list[tuple[str, str]]:

    sessions = {}
    for line in (export / "sft" / "asr" / "sessions.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            sessions[item["id"]] = item
    catalog = json.loads((export / "sft" / "asr" / "synth_catalog.json").read_text(encoding="utf-8"))
    tools = {t["name"]: t for app in catalog.get("apps", ()) for t in app.get("tools", ())}
    index = json.loads((index_path or export / "audit" / "index.json").read_text(encoding="utf-8"))
    cases = []
    for entry in index:
        for block in re.split(r"(?m)^(?=### )", Path(entry["file"]).read_text(encoding="utf-8")):
            if not block.startswith("### "):
                continue
            cid = block.split("|")[0][4:].strip()
            if cid not in entry["cases"]:
                raise SystemExit(f"{entry['file']}: case {cid} is not in the index entry")
            item = sessions[cid]
            extra = tool_lines(item, tools, block) + (speech_lines(item) if speech else [])
            cases.append((cid, block.rstrip() + "\n" + "\n".join(extra) + "\n"))
    want = sum(len(e["cases"]) for e in index)
    if not (len(cases) == want == len({c[0] for c in cases})):
        raise SystemExit(f"{len(cases)} case blocks found, the index lists {want}")
    return cases


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--export", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--per", type=int, default=12, help="cases per file")
    ap.add_argument("--index", type=Path, help="digest index when it is not <export>/audit/index.json (a frozen export)")
    ap.add_argument("--no-speech", action="store_true", help="leave the speech blocks out (a one-lens audit of the calls)")
    args = ap.parse_args(argv[1:])
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cases = cases_of(args.export.resolve(), args.index, speech=not args.no_speech)
    files = []
    for k in range(0, len(cases), args.per):
        chunk = cases[k : k + args.per]
        path = out / f"{args.prefix}_{len(files):02d}.md"
        path.write_text("\n".join(text for _, text in chunk), encoding="utf-8")
        files.append({"file": str(path), "n": len(chunk), "ids": [cid for cid, _ in chunk]})
    (out / f"{args.prefix}_index.json").write_text(json.dumps(files, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    short = [{**f, "ids": [i.removeprefix(ID_HEAD) for i in f["ids"]]} for f in files]
    (out / f"{args.prefix}_args.json").write_text(json.dumps({"files": short}, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(cases), "files": len(files), "sizes": [f["n"] for f in files], "args": str(out / f"{args.prefix}_args.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
