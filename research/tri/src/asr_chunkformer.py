from __future__ import annotations

import argparse
import json
import statistics as st
import time
from pathlib import Path

import torch
from chunkformer import ChunkFormerModel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--ids", type=Path, action="append", required=True)
    ap.add_argument("--model", default="khanhld/chunkformer-rnnt-large-vie")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    ids = set().union(*(set(p.read_text().split()) for p in a.ids))
    turns = []
    for line in open(a.train_jsonl, encoding="utf-8"):
        x = json.loads(line)
        if x["id"] in ids:
            turns.append(x["audio"])
            turns += [h["audio"] for h in x["history"] if h.get("role") == "user"]
    turns = sorted(set(turns))[: a.limit]
    base = a.train_jsonl.parent
    t0 = time.perf_counter()
    model = ChunkFormerModel.from_pretrained(a.model).to(a.device).eval()
    print(f"[load] {time.perf_counter() - t0:.1f}s device={a.device} params={sum(p.numel() for p in model.parameters()) / 1e6:.0f}M "
          f"turns={len(turns)}", flush=True)
    lat, rows = [], []
    for i, aud in enumerate(turns):
        t = time.perf_counter()
        with torch.inference_mode():
            text = model.batch_decode(audio_paths=[str(base / aud)], chunk_size=a.chunk_size,
                                      left_context_size=a.context, right_context_size=a.context)[0]
        if a.device == "cuda":
            torch.cuda.synchronize()
        lat.append(time.perf_counter() - t)
        rows.append({"audio": aud, "text": str(text).strip()})
        if i % 200 == 0:
            print(f"  {i}/{len(turns)} {lat[-1]:.3f}s | {rows[-1]['text'][:80]}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    s = sorted(lat)
    meta = {"model": a.model, "device": a.device, "chunk_size": a.chunk_size, "context": a.context, "turns": len(rows),
            "empty": sum(not r["text"] for r in rows), "lat_p50": st.median(s), "lat_p90": s[int(0.9 * len(s))], "lat_max": s[-1],
            "params_m": sum(p.numel() for p in model.parameters()) / 1e6,
            "gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if a.device == "cuda" else None}
    a.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[done]", meta)


if __name__ == "__main__":
    main()
