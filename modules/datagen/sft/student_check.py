from __future__ import annotations

import collections
import json
from pathlib import Path

from common.scoring import call_match
from modules.agent.v75.toolcall import parse_output

from modules.datagen.sft.rows import USER_TURN_RE
from modules.datagen.sft.rows import split
from modules.datagen.sft.rows import tool_specs

RUNS = ("student_prefix", "base_prefix", "student_free")
KEEP_RUNS = ("student_prefix", "base_prefix")
THINK_CLOSE = "\n</think>\n\n"
ASK_TOOL = "sys.ask_missing_info"


def _jl(p: Path):
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _last_user(prompt: str) -> str:
    parts = USER_TURN_RE.split(prompt)
    return parts[-1] if len(parts) > 1 else ""


def step_item(row: dict, key: str, group: str) -> tuple[dict | None, str]:

    sp = split(row)
    if sp is None:
        return None, "no_thinking_block"
    prompt, thinking, action = sp
    if not thinking:
        return None, "empty_thinking"
    catalog = tool_specs(prompt)
    calls, _ = parse_output(action, catalog)
    gold = [{"name": n, "arguments": a} for n, a in calls]
    last = _last_user(prompt)
    if gold:
        kind = (
            "ask"
            if gold[0]["name"] == ASK_TOOL
            else ("parallel" if len(gold) > 1 else "call")
        )
    else:
        kind = "stop" if "<tool_response>" in last else "no_call"
    mode = "asr" if "<user_speech" in last.split("<tool_response>")[0] else "text"
    return {
        "key": key,
        "prompt": prompt,
        "thinking": thinking,
        "gold": gold,
        "catalog": catalog,
        "kind": kind,
        "mode": mode,
        "group": group,
    }, "ok"


def layer_items(layer: Path) -> tuple[list[dict], dict]:

    items, stats = [], collections.Counter()
    for f in sorted(Path(layer).glob("rows_*.jsonl")):
        group = f.stem[len("rows_") :]
        seen = collections.Counter()
        for r in _jl(f):
            key = f"{group}:{r['id']}_{seen[r['id']]:02d}"
            seen[r["id"]] += 1
            it, why = step_item(r, key, group)
            stats[f"{group}: {why}"] += 1
            if it:
                items.append(it)
    return items, dict(sorted(stats.items()))


def judge(item: dict, out: dict) -> bool:

    if out.get("finish") in ("length", "error") and not out.get("forced_close"):
        return False
    calls, _ = parse_output(
        out.get("output", "").rsplit("</think>", 1)[-1], item["catalog"]
    )
    gold = item["gold"]
    if not gold:
        return not calls
    return len(calls) == len(gold) and all(
        call_match({"name": n, "arguments": a}, g, item["catalog"])
        for (n, a), g in zip(calls, gold)
    )


def score(items: list[dict], raw: dict[str, list[dict]], out_dir: Path) -> dict:

    by_key = {it["key"]: it for it in items}
    ok = {run: {} for run in RUNS}
    for run, rows in raw.items():
        for r in rows:
            if r["key"] in by_key:
                ok[run][r["key"]] = judge(by_key[r["key"]], r)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    S = collections.defaultdict(collections.Counter)
    with open(out_dir / "student_pass.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for k in sorted(by_key):
            it = by_key[k]
            p, b, n = (ok[r].get(k, False) for r in RUNS)
            keep = p or b
            f.write(
                json.dumps(
                    {
                        "key": k,
                        "keep": keep,
                        "prefix_ok": p,
                        "base_ok": b,
                        "noprefix_ok": n,
                    }
                )
                + "\n"
            )
            for g in ("ALL", f"{it['group']}/{it['kind']}/{it['mode']}"):
                S[g]["n"] += 1
                S[g]["kept"] += keep
                S[g]["student_prefix_ok"] += p
                S[g]["base_prefix_ok"] += b
                S[g]["student_free_ok"] += n
    summary = {
        "runs": sorted(r for r in raw if raw[r]),
        "groups": {
            g: {**dict(c), "keep_rate": round(c["kept"] / c["n"], 4)}
            for g, c in sorted(S.items())
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return summary


def main(argv=None):

    import argparse
    import json

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--layer", required=True, type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    items, stats = layer_items(args.layer)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.raw is not None:
        raw = json.loads(args.raw.read_text())
        result = score(items, raw, args.out)
    else:

        (args.out / "compatibility_items.json").write_text(
            json.dumps(items, ensure_ascii=False, indent=2) + "\n"
        )
        result = {
            "scope": "student_compatibility_preparation",
            "items": len(items),
            "statistics": stats,
            "physical_requests": 0,
            "release_eligible": False,
        }
        (args.out / "preparation.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
