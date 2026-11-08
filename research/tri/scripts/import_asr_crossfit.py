import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lifemate.data import user_audio_paths
from lifemate.spoken import to_spoken
from lifemate.textnorm import align, key, norm

ap = argparse.ArgumentParser()
ap.add_argument("--src", type=Path, required=True)
ap.add_argument("--train", type=Path, required=True)
ap.add_argument("--holdout", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()

asr = {r["audio"]: r["text"] for r in json.load(open(a.src, encoding="utf-8"))}
items = [json.loads(l) for l in open(a.train, encoding="utf-8") if l.strip()]
hold = {l.strip() for l in open(a.holdout, encoding="utf-8") if l.strip()}

ref = {}
for x in items:
    for h in x.get("history", []):
        if h.get("role") == "user" and h.get("audio"):
            ref[h["audio"]] = h.get("content") or h.get("text") or h.get("audio_text") or ""
    ref[x["audio"]] = x["audio_text"]

need = [p for x in items for p in user_audio_paths(x)]
miss = [p for p in need if p not in asr]
extra = set(asr) - set(need)


def wer(paths):
    e = n = exact = 0
    for p in paths:
        r, h = norm(to_spoken(ref.get(p, ""))), norm(asr.get(p, ""))
        ops = align(r, h, key)
        k = sum(op != "=" for op, _, _ in ops)
        e, n, exact = e + k, n + len(r), exact + (k == 0)
    return round(100 * e / max(n, 1), 2), exact, len(paths)


a.out.parent.mkdir(parents=True, exist_ok=True)
with open(a.out, "w", encoding="utf-8") as f:
    for p in dict.fromkeys(need):
        if p in asr:
            f.write(json.dumps({"audio": p, "text": asr[p]}, ensure_ascii=False) + "\n")
