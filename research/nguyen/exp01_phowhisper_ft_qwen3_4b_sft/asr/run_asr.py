import argparse, json, time
import numpy as np
import soundfile as sf
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True); ap.add_argument("--backend", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--batch", type=int, default=16); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
items = [json.loads(l) for l in open(a.manifest, encoding="utf-8") if l.strip()]
if a.limit:
    items = items[: a.limit]
torch.manual_seed(0)


def load(p):
    x, sr = sf.read(p, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    assert sr == 16000, sr
    return x


def run_whisper():
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model=a.model, torch_dtype=torch.float16, device="cuda:0")
    gen = {"language": "vi", "task": "transcribe", "num_beams": 1, "do_sample": False}
    START[0] = time.time()
    out = []
    for i in range(0, len(items), a.batch):
        chunk = items[i: i + a.batch]
        res = asr([load(it["audio"]) for it in chunk], batch_size=len(chunk), chunk_length_s=30, generate_kwargs=gen)
        out += [r["text"].strip() for r in res]
    return out


def run_qwen3asr():
    from qwen_asr import Qwen3ASRModel
    m = Qwen3ASRModel.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda:0")
    START[0] = time.time()
    out = []
    for i in range(0, len(items), a.batch):
        chunk = items[i: i + a.batch]
        res = m.transcribe(audio=[(load(it["audio"]), 16000) for it in chunk], language="Vietnamese")
        out += [(r.text if hasattr(r, "text") else str(r)).strip() for r in res]
    return out


def run_nemo():
    import glob
    import nemo.collections.asr as nemo_asr
    path = (glob.glob(a.model + "/*.nemo") or [a.model])[0]
    m = nemo_asr.models.ASRModel.restore_from(path, map_location="cuda:0").eval()
    START[0] = time.time()
    res = m.transcribe([it["audio"] for it in items], batch_size=a.batch)
    res = res[0] if isinstance(res, tuple) else res
    return [(r.text if hasattr(r, "text") else str(r)).strip() for r in res]


START = [None]
t0 = time.time()
hyps = {"whisper": run_whisper, "qwen3asr": run_qwen3asr, "nemo": run_nemo}[a.backend]()
wall = time.time() - START[0]
load_s = START[0] - t0
audio_s = sum(it["dur"] for it in items)
with open(a.out, "w", encoding="utf-8", newline="\n") as f:
    for it, h in zip(items, hyps):
        f.write(json.dumps({"utt": it["utt"], "hyp": h}, ensure_ascii=False) + "\n")
meta = {"model": a.model, "backend": a.backend, "n": len(items), "audio_s": round(audio_s, 1), "wall_s": round(wall, 1),
        "rtfx": round(audio_s / wall, 1), "load_s": round(load_s, 1), "gpu": torch.cuda.get_device_name(0), "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
json.dump(meta, open(a.out + ".meta.json", "w"), indent=1)
print(json.dumps(meta))
