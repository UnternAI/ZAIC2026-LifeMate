from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import gs_common
from gs_common import OUTPUTS, holdout0_ids

NORMAL_STOPS = {"user_stop", "agent_stop", "stop_tool"}


def token_counter():
    try:
        from tokenizers import Tokenizer
        for p in sorted(Path.home().glob(".cache/huggingface/hub/models--Qwen--Qwen3*-4B*/snapshots/*/tokenizer.json")):
            tok = Tokenizer.from_file(str(p))
            return (lambda s: len(tok.encode(s).ids)), p.parts[-4]
    except Exception:
        pass
    return (lambda s: (len(s) + 2) // 3), "chars/3 estimate"


def current_turns(messages: list[dict]) -> list[dict]:

    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    return [m for m in messages[last_user + 1:] if m.get("role") == "assistant"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True, help="run tags as written by eval_gs (e.g. ab_think_s0_tb512)")
    ap.add_argument("--max-reasoning-tokens", type=int, default=512)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    count, counter_name = token_counter()
    hold = set(holdout0_ids())

    kept, reasons, seen_ids = {}, Counter(), set()
    per_beh = Counter()
    for tag in a.tags:
        rows = {r["id"]: r for r in map(json.loads, open(OUTPUTS / f"duy_exp05_train_{tag}_rows.jsonl", encoding="utf-8"))}
        trajs = {t["id"]: t for t in map(json.loads, open(OUTPUTS / f"duy_exp05_train_{tag}_traj.jsonl", encoding="utf-8"))}
        assert not set(rows) & hold, f"{tag}: holdout_0 ids must not be training data"
        for i, r in rows.items():
            if i not in seen_ids:
                seen_ids.add(i)
                per_beh[r["behaviour"]] += 1
            if i in kept:
                continue
            why = None
            if r["score"] < 1 - 1e-9:
                why = "score<1"
            elif r.get("termination") not in NORMAL_STOPS:
                why = f"termination:{r.get('termination')}"
            elif r.get("truncated"):
                why = "truncated"
            elif r.get("blocked") or r.get("llm_errors"):
                why = "blocked_or_llm_error"
            msgs = trajs[i]["messages"]
            toks = [count(m.get("reasoning") or "") for m in current_turns(msgs) if m.get("tool_calls")]
            if why is None and any(t > a.max_reasoning_tokens for t in toks):
                why = "reasoning_too_long"
            if why is None and not any(toks):
                why = "no_reasoning_on_call_turns" if any(m.get("tool_calls") for m in current_turns(msgs)) else None
            if why:
                reasons[why] += 1
                continue
            kept[i] = {"id": i, "behaviour": r["behaviour"], "source_tag": tag, "messages": msgs,
                       "tools": trajs[i]["tools"], "reasoning_tokens": toks}

    out = OUTPUTS / f"duy_exp07_think_sft_{a.out}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for row in kept.values():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    all_toks = sorted(t for r in kept.values() for t in r["reasoning_tokens"])
    pct = lambda q: all_toks[min(len(all_toks) - 1, int(q * len(all_toks)))] if all_toks else 0
    kb = Counter(r["behaviour"] for r in kept.values())
    stats = {"tags": a.tags, "ids_seen": len(seen_ids), "kept": len(kept), "kept_by_behaviour": dict(kb),
             "seen_by_behaviour": dict(per_beh), "rejected": dict(reasons), "token_counter": counter_name,
             "reasoning_tokens_per_call_turn": {"n": len(all_toks), "p50": pct(0.5), "p90": pct(0.9), "max": pct(1.0)},
             "max_reasoning_tokens": a.max_reasoning_tokens}
    json.dump(stats, open(OUTPUTS / f"duy_exp07_think_sft_{a.out}_stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
