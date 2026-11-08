from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src")]
from teacher_r3 import rewrite_all


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rewrite", type=Path, required=True)
    ap.add_argument("--post", type=Path, required=True)
    ap.add_argument("--selected", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    key = lambda r: (r["sample_id"], r.get("input", "text"), int(r["step_index"]))
    out = {}
    for r in jl(a.rewrite):
        out[key(r)] = {**r, "source": "rewrite"}
    for r in jl(a.post):
        k = key(r)
        if k in out:
            continue
        if r.get("n_ir", 0) > 0:
            out[k] = {**r, "source": "teacher_ir"}
        elif r["category"] == "text_empty":
            out[k] = {**r, "source": "fill"}
    for r in jl(a.selected):
        k = key(r)
        if k in out or r["category"] != "text_empty_time" or "⟦" in r["reasoning"]:
            continue
        text, n, bad, wrong = rewrite_all(r["reasoning"])
        out[k] = {"sample_id": r["sample_id"], "step_index": int(r["step_index"]), "input": r["input"], "reasoning": text,
                  "category": r["category"], "source": "fill"}
    with open(a.out, "w", encoding="utf-8") as f:
        for k in sorted(out):
            r = out[k]
            f.write(json.dumps({x: r[x] for x in ("sample_id", "step_index", "input", "reasoning", "category", "source")},
                               ensure_ascii=False) + "\n")
    st = collections.Counter((r["category"], r["source"]) for r in out.values())
    print(len(out), "bước")
    for (c, s), n in sorted(st.items()):
        print(f"  {c:16s} {s:10s} {n}")


if __name__ == "__main__":
    main()
