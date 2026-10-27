from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lifemate.data import load_split, read_wav


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--ids", type=Path, action="append", required=True)
    ap.add_argument("--model", default="vinai/PhoWhisper-medium")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num-beams", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    ids = set().union(*(set(p.read_text().split()) for p in a.ids))
    turns = []
    for x in load_split(a.root, "train"):
        if x["id"] in ids:
            turns.append(x["audio"])
            turns += [h["audio"] for h in x["history"] if h.get("role") == "user"]
    turns = sorted(set(turns))[: a.limit]
    t0 = time.perf_counter()
    proc = AutoProcessor.from_pretrained(a.model)
    dtype = torch.float16 if a.device == "cuda" else torch.float32
    model = AutoModelForSpeechSeq2Seq.from_pretrained(a.model, dtype=dtype).to(a.device).eval()
    sr = proc.feature_extractor.sampling_rate
    print(f"[load] {time.perf_counter() - t0:.1f}s sr={sr} params={sum(p.numel() for p in model.parameters()) / 1e6:.0f}M "
          f"turns={len(turns)}", flush=True)
    lat, rows, over30 = [], [], 0
    for i, aud in enumerate(turns):
        wav = read_wav(a.root / "train" / aud)
        over30 += len(wav) > 30 * sr
        t = time.perf_counter()
        feats = proc(wav, sampling_rate=sr, return_tensors="pt").input_features.to(a.device, dtype=dtype)
        with torch.inference_mode():
            ids_out = model.generate(feats, language="vi", task="transcribe", num_beams=a.num_beams, do_sample=False,
                                     max_new_tokens=220)
        text = proc.batch_decode(ids_out, skip_special_tokens=True)[0].strip()
        if a.device == "cuda":
            torch.cuda.synchronize()
        lat.append(time.perf_counter() - t)
        rows.append({"audio": aud, "text": text})
        if i % 200 == 0:
            print(f"  {i}/{len(turns)} {lat[-1]:.3f}s | {text[:80]}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    s = sorted(lat)
    meta = {"model": a.model, "device": a.device, "num_beams": a.num_beams, "turns": len(rows), "over_30s": over30,
            "empty": sum(not r["text"] for r in rows), "lat_p50": st.median(s), "lat_p90": s[int(0.9 * len(s))], "lat_max": s[-1],
            "params_m": sum(p.numel() for p in model.parameters()) / 1e6,
            "gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if a.device == "cuda" else None}
    a.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[done]", meta)


if __name__ == "__main__":
    main()
