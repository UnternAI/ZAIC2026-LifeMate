from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _obj(value):
    return json.loads(value) if isinstance(value, str) else value


def slots_of(export: Path) -> dict[str, tuple[str, str]]:

    out: dict[str, tuple[str, str]] = {}
    for path in sorted((export / "split").glob("*/*.jsonl")):
        if path.name.endswith(("_worlds.jsonl", "_asr_cache.jsonl")):
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                meta = _obj(item.get("_meta") or {})
                out[item["id"]] = (str(meta.get("family")), str(meta.get("slot")))
    return out


def lost_values(session: dict) -> list[tuple[int, list[str]]]:

    from modules.datagen.checks.episode.textutil import reference_year
    from modules.datagen.sources.asr.base import make_render
    from modules.datagen.sources.asr.base import parse_block
    from modules.datagen.sources.asr.base import survives
    from modules.datagen.sources.asr.base import to_spoken
    from modules.datagen.sources.base import stated_values

    history = _obj(session.get("history") or [])
    year = reference_year((session.get("context") or {}).get("current_time"))

    final = (_obj(session.get("label") or {}).get("tool_calls")) or []
    repeated = set(stated_values(session.get("audio_text") or "", final))
    out, n = [], -1
    for i, turn in enumerate(history):
        if turn.get("role") != "user":
            continue
        n += 1
        after = history[i + 1] if i + 1 < len(history) else {}
        calls = after.get("tool_calls") or [] if after.get("role") == "assistant" else []
        text, block = turn.get("audio_text") or "", turn.get("asr_text")
        values = stated_values(text, calls)
        values += [v for v in stated_values(text, final) if v not in repeated and v not in values]
        if not values or not block:
            continue
        render = make_render(parse_block(block), (), to_spoken(text))
        lost = [v for v in values if survives(v, render, now_year=year) is None]
        if lost:
            out.append((n, lost))
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--export", action="append", required=True, type=Path)
    args = ap.parse_args(argv[1:])
    sessions = turns = 0
    hits: list[dict] = []
    resolve: dict[str, set[str]] = {}
    for export in args.export:
        where = slots_of(export)
        path = export / "sft" / "asr" / "sessions.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else ():
            if not line.strip():
                continue
            session = json.loads(line)
            sessions += 1
            turns += sum(1 for t in _obj(session.get("history") or []) if t.get("role") == "user")
            for turn, lost in lost_values(session):
                family, slot = where.get(session["id"], ("?", "?"))
                hits.append({"family": family, "slot": slot, "case": session["id"], "earlier_turn": turn, "lost": lost})
                resolve.setdefault(family, set()).add(slot)
    print(json.dumps({"sessions": sessions, "earlier_user_turns": turns, "hits": hits, "resolve": {f: sorted(s) for f, s in sorted(resolve.items())}}, ensure_ascii=False, indent=1))
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
