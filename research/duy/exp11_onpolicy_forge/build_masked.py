from __future__ import annotations

import json
from pathlib import Path

O = Path(__file__).resolve().parents[2] / "outputs" / "duy_exp11"


def mask(row: dict) -> dict:
    segs = row["segments"]
    if len(segs) == 3:
        return row
    head, sep, act = segs[1][0].partition("\n</think>")
    assert sep and act.startswith("\n\n") and act.endswith("<|im_end|>"), segs[1][0][-80:]
    return {"id": row["id"], "segments": [segs[0], ["\n</think>", 0], [act, 1]]}


def main():
    rows = [json.loads(l) for l in open(O / "sft_contR_A.jsonl", encoding="utf-8")]
    out, n = [], 0
    for r in rows:
        if r["id"].startswith("gl_"):
            r = mask(r)
            n += 1
        out.append(r)
    with open(O / "sft_contM_A.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"contM_A: {len(out)} rows, {n} new rows masked (thinking not trained, not shown)")


if __name__ == "__main__":
    main()
