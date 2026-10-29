from __future__ import annotations

import json
import sys
from collections import Counter

from common.env import load_catalog, load_samples, new_env
from common.scoring import call_match, gold_hash, score_sample

ASK = "sys.ask_missing_info"
cat = load_catalog("train")
S = {s["id"]: s for s in load_samples("train")}


def fold(x) -> str:
    return " ".join(str(x).lower().split())


def kind(name: str) -> str:
    return cat.get(name, {}).get("kind", "?")


def props(name: str):
    p = cat.get(name, {}).get("parameters", {})
    return p.get("properties", {}), set(p.get("required", []))


def run(sid: str, calls: list[dict]):
    env = new_env("train", sid)
    res = [env.call(c["name"], c["arguments"]) for c in calls]
    return env.get_state_hash(), res


def read_drop(pred, sample, res, mode):
    said = fold(sample.get("audio_text") or "") + " " + fold(json.dumps(sample.get("history") or [], ensure_ascii=False))
    out = []
    for c in pred:
        a = dict(c.get("arguments") or {})
        if kind(c["name"]) == "read":
            _, req = props(c["name"])
            a = {k: v for k, v in a.items() if k in req or (mode == "not_in_request" and fold(v) in said)}
        out.append({"name": c["name"], "arguments": a})
    return out


def ground(pred, sample, res):
    ev = fold(" ".join([sample.get("audio_text") or "", json.dumps(sample.get("history") or [], ensure_ascii=False),
                        json.dumps(sample.get("context") or {}, ensure_ascii=False)]))
    out = []
    for i, c in enumerate(pred):
        pool = ev + " " + fold(" ".join(json.dumps(r, ensure_ascii=False, default=str) for r in res[:i]))
        pr, req = props(c["name"])
        a = dict(c.get("arguments") or {})
        for k in list(a):
            p = pr.get(k, {})
            if k in req or not isinstance(a[k], str) or "enum" in p or "format" in p or p.get("x-ref"):
                continue
            if fold(a[k]) not in pool:
                del a[k]
        out.append({"name": c["name"], "arguments": a})
    return out


def transform(mode, pred, sample, gold, res):
    if mode == "ask_canon":
        return ask_canon(pred, sample, res)
    if mode.startswith("oracle_"):
        return oracle(pred, gold, mode.split("_", 1)[1])
    if mode.startswith("read_"):
        return read_drop(pred, sample, res, mode.split("_", 1)[1])
    return ground(pred, sample, res)


def main():
    for path in sys.argv[1:]:
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        for mode in MODES:
            fired = wins = losses = 0
            d, by_beh = 0.0, Counter()
            for r in rows:
                s, pred = S[r["id"]], r.get("pred") or []
                if not pred:
                    continue
                gold = s["label"]["tool_calls"]
                res = run(r["id"], pred)[1] if mode in ("read_not_in_request", "ground") else []
                new = transform(mode, pred, s, gold, res)
                if new == pred:
                    continue
                fired += 1
                sc = score_sample(new, run(r["id"], new)[0], gold, gold_hash("train", s), cat)
                d += sc - r["score"]
                wins += sc > r["score"] + 1e-9
                losses += sc < r["score"] - 1e-9
                by_beh[r["behaviour"]] += sc - r["score"]
            beh = {k: round(100 * v / len(rows), 2) for k, v in by_beh.items()}
            print(f"{path.rsplit('/', 1)[-1]} {mode}: n={len(rows)} fired={fired} wins={wins} losses={losses} "
                  f"delta={100 * d / len(rows):+.2f} by_behaviour={beh}")


if __name__ == "__main__":
    main()
