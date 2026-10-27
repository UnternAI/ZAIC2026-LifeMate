from __future__ import annotations

import json
import random
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lifemate.textnorm import norm


def load_extra(manifest: Path, max_dur: float = 20.0) -> tuple[list[dict], int]:

    manifest = Path(manifest)
    out, skipped = [], 0
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            p = manifest.parent / r["audio_file"]
            with wave.open(str(p), "rb") as w:
                dur = w.getnframes() / w.getframerate()
            if dur > max_dur:
                skipped += 1
                continue
            out.append({"id": f"ext:{r['id']}", "audio": r["audio_file"], "path": str(p), "dur": dur,
                        "label": " ".join(norm(r["spoken_text"])).upper(), "source": r.get("source", "extra")})
    return out, skipped


def load_wave(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000 and w.getsampwidth() == 2, path
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(axis=1)
    return x


def make_mixed_batches(main: list[dict], replay: list[dict], max_sec: float, ratio: float, seed: int,
                       max_utts: int = 64) -> list[list[dict]]:

    mb = make_batches(main, max_sec * (1 - ratio), True, seed, max_utts)
    rs = sorted(replay, key=lambda u: u["dur"])
    total = sum(u["dur"] for u in rs)
    chunks, cur, acc, k = [], [], 0.0, 1
    for u in rs:
        cur.append(u)
        acc += u["dur"]
        if acc >= total * k / len(mb) and len(chunks) < len(mb) - 1:
            chunks.append(cur)
            cur, k = [], k + 1
    chunks.append(cur)
    chunks += [[] for _ in range(len(mb) - len(chunks))]
    random.Random(seed + 1).shuffle(chunks)
    return [b + c for b, c in zip(mb, chunks)]


def make_batches(utts: list[dict], max_sec: float, shuffle: bool, seed: int, max_utts: int = 64) -> list[list[dict]]:

    s = sorted(utts, key=lambda u: u["dur"])
    batches, cur, tot = [], [], 0.0
    for u in s:
        if cur and (tot + u["dur"] > max_sec or len(cur) >= max_utts):
            batches.append(cur)
            cur, tot = [], 0.0
        cur.append(u)
        tot += u["dur"]
    if cur:
        batches.append(cur)
    if shuffle:
        random.Random(seed).shuffle(batches)
    return batches
