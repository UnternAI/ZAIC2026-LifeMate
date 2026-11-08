from __future__ import annotations

import collections
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
O = REPO / "outputs" / "duy_exp11"


def main():
    v5e = [json.loads(l) for l in open(O / "sft_v5e_A.jsonl", encoding="utf-8")]
    old = [r for r in v5e if not r["id"].startswith("gl_")]
    new = [r for r in v5e if r["id"].startswith("gl_")]
    assert len(old) == 5921 and len(new) == 533, (len(old), len(new))
    rng = random.Random(0)
    probe = rng.sample(old, 64)
    asr = [r for r in old if "<user_speech>" in r["segments"][0][0]]
    txt = [r for r in old if "<user_speech>" not in r["segments"][0][0]]
    k = 2 * len(new)
    k_asr = round(k * len(asr) / len(old))
    replay = rng.sample(txt, k - k_asr) + rng.sample(asr, k_asr)
    arms = {"contR_A": new + replay, "contF_A": new + old}
    rep = {}
    for name, rows in arms.items():
        rng.shuffle(rows)
        with open(O / f"sft_{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        rep[name] = {"rows": len(rows), "new": len(new),
                     "v5d_text": sum(1 for r in rows if not r["id"].startswith("gl_") and "<user_speech>" not in r["segments"][0][0]),
                     "v5d_asr": sum(1 for r in rows if "<user_speech>" in r["segments"][0][0])}
    with open(O / "sft_v5d_probe64.jsonl", "w", encoding="utf-8") as f:
        for r in probe:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
