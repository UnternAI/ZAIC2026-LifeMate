import argparse, json, os, sys
import jiwer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textnorm import norm, english_tokens, proper_spans, number_spans

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True); ap.add_argument("hyps", nargs="+"); ap.add_argument("--json")
a = ap.parse_args()
ref = {it["utt"]: it for it in map(json.loads, open(a.manifest, encoding="utf-8"))}


def score(path):
    hyp = {h["utt"]: h["hyp"] for h in map(json.loads, open(path, encoding="utf-8"))}
    utts = [u for u in ref if u in hyp]
    R = [norm(ref[u]["text"]) or "trống" for u in utts]
    H = [norm(hyp[u]) for u in utts]
    wer = jiwer.wer(R, H); cer = jiwer.cer(R, H)
    nm = [0, 0]; nb = [0, 0]; en = [0, 0]; exact = 0
    for u, r, h in zip(utts, R, H):
        hh = f" {h} "
        for s in proper_spans(ref[u]["text"]):
            nm[1] += 1; nm[0] += f" {s} " in hh
        for s in number_spans(ref[u]["text"]):
            nb[1] += 1; nb[0] += f" {s} " in hh
        for t in english_tokens(ref[u]["text"]):
            en[1] += 1; en[0] += f" {t} " in hh
        exact += r == h
    meta = {}
    if os.path.exists(path + ".meta.json"):
        meta = json.load(open(path + ".meta.json"))
    return {"name": os.path.basename(path).replace(".jsonl", ""), "n": len(utts), "wer": round(100 * wer, 2), "cer": round(100 * cer, 2),
            "name_acc": round(100 * nm[0] / max(1, nm[1]), 1), "n_names": nm[1], "number_acc": round(100 * nb[0] / max(1, nb[1]), 1), "n_numbers": nb[1],
            "english_acc": round(100 * en[0] / max(1, en[1]), 1), "n_english": en[1], "sent_acc": round(100 * exact / len(utts), 1),
            "rtfx": meta.get("rtfx"), "mem_gb": meta.get("max_mem_gb")}


rows = [score(p) for p in a.hyps]
cols = ["name", "n", "wer", "cer", "sent_acc", "name_acc", "number_acc", "english_acc", "rtfx", "mem_gb"]
print(" | ".join(f"{c:>12s}" for c in cols))
for r in sorted(rows, key=lambda r: r["wer"]):
    print(" | ".join(f"{str(r[c]):>12s}" for c in cols))
print(f"(spans: names={rows[0]['n_names']} numbers={rows[0]['n_numbers']} english={rows[0]['n_english']})")
if a.json:
    json.dump(rows, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
