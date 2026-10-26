import argparse, importlib, json, os, random, sys, time
import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from .tools import load_catalog
from .agent import run_episode
from . import llm_client

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--split", required=True); ap.add_argument("--asr", required=True)
ap.add_argument("--n-long", type=int, default=20); ap.add_argument("--n-random", type=int, default=30); ap.add_argument("--out", required=True)
a = ap.parse_args()
root = os.path.abspath(a.root)
sys.path.insert(0, os.path.join(root, a.split))
zt = importlib.import_module("zaic_tools")
tools, apps = load_catalog(os.path.join(root, a.split, f"{a.split}_tools_catalog.json"))
items = [json.loads(l) for l in open(os.path.join(root, a.split, f"{a.split}.jsonl"), encoding="utf-8") if l.strip()]


def audio_paths(it):
    return [os.path.join(root, a.split, h["audio"]) for h in it["history"] if h["role"] == "user"] + [os.path.join(root, a.split, it["audio"])]


dur = {it["id"]: sum(sf.info(p).duration for p in audio_paths(it)) for it in items}
longest = sorted(items, key=lambda it: -dur[it["id"]])[: a.n_long]
rest = [it for it in items if it not in longest]
pick = longest + random.Random(0).sample(rest, min(a.n_random, len(rest)))

proc = WhisperProcessor.from_pretrained(a.asr, language="vietnamese", task="transcribe")
asr = WhisperForConditionalGeneration.from_pretrained(a.asr, torch_dtype=torch.float16).to("cuda:0").eval()
asr.generation_config.language = "vi"; asr.generation_config.task = "transcribe"; asr.generation_config.forced_decoder_ids = None


def transcribe(paths):
    xs = [sf.read(p, dtype="float32")[0] for p in paths]
    feats = proc.feature_extractor(xs, sampling_rate=16000, return_tensors="pt").input_features.to("cuda:0", torch.float16)
    with torch.inference_mode():
        out = asr.generate(feats, num_beams=1, do_sample=False, max_new_tokens=200)
    return [t.strip() for t in proc.tokenizer.batch_decode(out, skip_special_tokens=True)]


transcribe(audio_paths(pick[0]))
os.makedirs(os.path.dirname(a.out), exist_ok=True)
rows = []
with open(a.out, "w", encoding="utf-8", newline="\n") as f:
    for it in pick:
        t0 = time.time()
        texts = transcribe(audio_paths(it))
        torch.cuda.synchronize(); t1 = time.time()
        env = zt.ToolEnv(a.split, it["id"], root=root)
        tr = run_episode(it, env, tools, apps, texts, llm_client.chat)
        t2 = time.time()
        r = {"id": it["id"], "audio_s": round(dur[it["id"]], 1), "turns_audio": len(texts), "asr_s": round(t1 - t0, 2),
             "agent_s": round(t2 - t1, 2), "total_s": round(t2 - t0, 2), "llm_turns": tr.get("turns"), "stop": tr.get("stop")}
        rows.append(r); f.write(json.dumps(r) + "\n"); f.flush()


def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))]


for k in ("asr_s", "agent_s", "total_s"):
    v = [r[k] for r in rows]
    print(f"{k:8s} p50 {pct(v, .5):6.2f}  p90 {pct(v, .9):6.2f}  p95 {pct(v, .95):6.2f}  max {max(v):6.2f}")
print("samples over 30 s:", sum(r["total_s"] > 30 for r in rows), "of", len(rows))
print("peak ASR GPU memory GB:", round(torch.cuda.max_memory_allocated() / 2**30, 2))
