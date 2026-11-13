from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from authored_audit_chunks import audit_sha, speech_lines, tool_lines, source_binding
from authored_audit_inputs import case_inputs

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


def call_lines(calls: list, results: list, limit: int) -> list[str]:
    out = []
    for i, call in enumerate(calls):
        if call.get("name") == ASK:
            args = call.get("arguments") or {}
            out.append(f"  {i + 1}. ASKS the user for {args.get('params')} of {args.get('tool_name')}")
            continue
        result = results[i] if i < len(results) else None
        out.append(f"  {i + 1}. {call.get('name')}({short(call.get('arguments') or {}, 260)})")
        out.append(f"       -> {short(result, limit)}")
    if calls and calls[-1].get("name") != ASK:
        out.append("end: stopped after these calls")
    return out


def same_calls(a: list, b: list) -> bool:

    key = lambda calls: [(c.get("name"), json.dumps(c.get("arguments") or {}, ensure_ascii=False, sort_keys=True)) for c in calls]
    return key(a) == key(b)


TRAINED_HEAD = "calls the training rows hold (the solver's own accepted episode; it differs from the calls above, and THESE are what a student learns):"


def trained_block(item: dict, trained: dict[str, dict], limit: int) -> str:

    gold = (_obj(item.get("label") or {})).get("tool_calls") or []
    shown: list[tuple[str, list, list]] = []
    for track in ("asr", "text"):
        label = _obj((trained.get(track) or {}).get("label") or {})
        calls = label.get("tool_calls") or []
        if track not in trained or same_calls(gold, calls) or any(same_calls(calls, c) for _, c, _ in shown):
            continue
        shown.append((track, calls, label.get("tool_results") or []))
    out = []
    for track, calls, results in shown:
        head = TRAINED_HEAD if len(shown) == 1 else TRAINED_HEAD[:-1] + f" [{'speech' if track == 'asr' else 'text'} track]:"
        out += [head, *(call_lines(calls, results, limit) or ["  none (the assistant answered without a tool)"])]
    return "\n".join(out)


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
    lines += call_lines(calls, results, limit)
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--export", required=True, type=Path)
    ap.add_argument("--per-file", type=int, default=60)
    ap.add_argument("--result-chars", type=int, default=420)
    ap.add_argument("--cache", type=Path, help="jsonl of earlier verdicts keyed by the digest text's sha256")
    ap.add_argument("--out", type=Path, help="where the digest files go (default <export>/audit); use it for a frozen export")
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
    if len({it["id"] for it in items}) != len(items):
        raise SystemExit("duplicate case ids in audit input")
    items.sort(key=lambda it: (str(_obj(it.get("_meta") or {}).get("family")), str(_obj(it.get("_meta") or {}).get("slot")), it["id"]))

    trained: dict[str, dict[str, dict]] = {}
    for track in ("text", "asr"):
        path = export / "sft" / track / "sessions.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else ():
            if line.strip():
                session = json.loads(line)
                per_case = trained.setdefault(session["id"], {})
                if track in per_case:
                    raise SystemExit("duplicate session/track in audit input")
                per_case[track] = session
    catalog = json.loads((export / "sft/asr/synth_catalog.json").read_text(encoding="utf-8"))
    tools = {t["name"]: t for app in catalog.get("apps", ()) for t in app.get("tools", ())}
    frozen = source_binding(export)
    inputs = case_inputs(export, {it["id"] for it in items}, trained)
    out = args.out.resolve() if args.out else export / "audit"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("digest_*.md"):
        old.unlink()

    judged: set[str] = set()
    if args.cache and args.cache.is_file():
        rows = [json.loads(line) for line in args.cache.read_text(encoding="utf-8").splitlines() if line.strip()]
        judged = {r["sha"] for r in rows if r.get("verdict") in ("ok", "reject")}
    texts, shas = {}, {}
    differing = 0
    for it in items:
        text = digest(it, args.result_chars, history_results=True, others=True)
        extra = trained_block(it, trained.get(it["id"]) or {}, args.result_chars)
        if extra:
            text += "\n" + extra
            differing += 1
        session = (trained.get(it["id"]) or {}).get("asr")
        if session is None:
            raise SystemExit(f"{it['id']}: no speech session; audit input is incomplete")
        text += "\n" + "\n".join(tool_lines(session, tools, text) + speech_lines(session))

        complete = {"case": it, "trained": trained.get(it["id"]), "tools": tools, "inputs": inputs[it["id"]]}
        identity = hashlib.sha256(json.dumps(complete, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        text += "\ncomplete input sha256: " + identity
        texts[it["id"]] = text
        shas[it["id"]] = audit_sha(text)
    if source_binding(export) != frozen:
        raise SystemExit("audit source changed while building digest")
    (out / "binding.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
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
    print(json.dumps({"cases": total, "to_audit": len(items), "already_judged": total - len(items), "files": len(files), "dir": str(out),
                      "cases_whose_rows_train_other_calls_than_the_label": differing}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
