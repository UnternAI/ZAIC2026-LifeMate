from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ASK = "sys.ask_missing_info"


def _obj(value):
    return json.loads(value) if isinstance(value, str) else value


def short(value, limit: int) -> str:
    text = json.dumps(value, ensure_ascii=False, separators=(", ", ": "))
    return text if len(text) <= limit else text[: limit - 1] + "…"


def history_lines(history: list, limit: int, results: bool = False) -> list[str]:

    out = []
    for turn in history or ():
        role = "U" if turn.get("role") == "user" else "A"
        text = turn.get("content") or turn.get("audio_text") or turn.get("text") or ""
        out.append(f"  {role}: {str(text)[:300]}")
        returned = turn.get("tool_results") or []
        for i, call in enumerate(turn.get("tool_calls") or ()):
            name = call.get("name") or (call.get("function") or {}).get("name")
            args = call.get("arguments") or (call.get("function") or {}).get("arguments")
            out.append(f"     call {name}({short(_obj(args) or {}, 160)})")
            if results and i < len(returned):
                out.append(f"       -> {short(_obj(returned[i]), limit)}")
        if turn.get("role") == "tool":
            out[-1] = f"     result {short(_obj(turn.get('content')), limit)}"
    return out


def other_apps(context: dict, calls: list) -> list[str]:

    used = set()
    for call in calls:
        name = (call.get("arguments") or {}).get("tool_name") if call.get("name") == ASK else call.get("name")
        used.add(str(name).split(".")[0])
    out = []
    for app, spec in (context.get("installed_apps") or {}).items():
        if app not in used and app != "sys":
            tools = ", ".join(str(t).split(".", 1)[-1] for t in (spec or {}).get("tools") or ())
            out.append(f"{app} [{short(tools, 110)}]")
    return out


def digest(item: dict, limit: int, history_results: bool = False, others: bool = False) -> str:
    meta = _obj(item.get("_meta") or {})
    context = _obj(item.get("context") or {})
    label = _obj(item.get("label") or {})
    calls = label.get("tool_calls") or []
    results = label.get("tool_results") or []
    lines = [
        f"### {item['id']} | {meta.get('family')} | {meta.get('slot')} | flow {meta.get('flow')} | {meta.get('behaviour')}",
        f"now: {context.get('current_time')}; user: {short(context.get('user_profile') or {}, 200)}",
    ]
    hist = history_lines(_obj(item.get("history") or []), limit, history_results)
    if hist:
        lines += ["earlier turns:", *hist]
    lines.append(f"request: \"{item.get('audio_text')}\"")
    if others:
        rest = other_apps(context, calls)
        if rest:
            lines.append("other installed apps (not called): " + "; ".join(rest))
    lines.append("verified calls:" if calls else "verified calls: none (the assistant answered without a tool)")
    for i, call in enumerate(calls):
        if call.get("name") == ASK:
            args = call.get("arguments") or {}
            lines.append(f"  {i + 1}. ASKS the user for {args.get('params')} of {args.get('tool_name')}")
            continue
        result = results[i] if i < len(results) else None
        lines.append(f"  {i + 1}. {call.get('name')}({short(call.get('arguments') or {}, 260)})")
        lines.append(f"       -> {short(result, limit)}")
    if calls and calls[-1].get("name") != ASK:
        lines.append("end: stopped after these calls")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--export", required=True, type=Path)
    ap.add_argument("--per-file", type=int, default=60)
    ap.add_argument("--result-chars", type=int, default=420)
    ap.add_argument("--cache", type=Path, help="jsonl of earlier verdicts keyed by the digest text's sha256")
    args = ap.parse_args(argv[1:])
    export = args.export.resolve()
    items = []
    for path in sorted((export / "split").glob("*/*.jsonl")):
        if path.name.endswith(("_worlds.jsonl", "_asr_cache.jsonl")):
            continue
        items += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not items:
        print("no session in the export's split folder", file=sys.stderr)
        return 1
    items.sort(key=lambda it: (str(_obj(it.get("_meta") or {}).get("family")), str(_obj(it.get("_meta") or {}).get("slot")), it["id"]))
    out = export / "audit"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("digest_*.md"):
        old.unlink()


    judged: set[str] = set()
    if args.cache and args.cache.is_file():
        rows = [json.loads(line) for line in args.cache.read_text(encoding="utf-8").splitlines() if line.strip()]
        judged = {r["sha"] for r in rows if r.get("verdict") in ("ok", "reject")}
    sha = lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest()
    texts, shas = {}, {}
    for it in items:


        first, full = digest(it, args.result_chars), digest(it, args.result_chars, history_results=True)
        new = digest(it, args.result_chars, history_results=True, others=True)
        texts[it["id"]] = first if sha(first) in judged else full if sha(full) in judged else new
        shas[it["id"]] = sha(texts[it["id"]])
    (out / "all_cases.json").write_text(json.dumps(shas, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    total = len(items)
    items = [it for it in items if shas[it["id"]] not in judged]
    files, chunk, family = [], [], None
    for it in items:
        fam = _obj(it.get("_meta") or {}).get("family")
        if chunk and len(chunk) >= args.per_file and fam != family:
            files.append(chunk)
            chunk = []
        chunk.append(it)
        family = fam
    if chunk:
        files.append(chunk)
    index = []
    for k, chunk in enumerate(files):
        path = out / f"digest_{k:02d}.md"
        path.write_text("\n\n".join(texts[it["id"]] for it in chunk) + "\n", encoding="utf-8")
        index.append({"file": str(path), "cases": [it["id"] for it in chunk]})
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"cases": total, "to_audit": len(items), "already_judged": total - len(items), "files": len(files), "dir": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
