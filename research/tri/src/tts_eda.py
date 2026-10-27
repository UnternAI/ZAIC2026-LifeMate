from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_eval import utt_metrics
from lifemate.asr import Gipformer
from lifemate.data import load_split, read_wav
from lifemate.textnorm import norm


VI_SYL = re.compile(r"(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdghklmnprstvx])?[aeiouy]{1,3}(ch|ng|nh|[cmnpt])?")


def words(t):
    return re.findall(r"[^\W_]+", t.lower())


def jacc(a, b):
    A, B = set(a), set(b)
    return len(A & B) / max(1, len(A | B))


def acoustic(path):
    x = read_wav(Path(path)).astype(np.float64)
    win, hop = 400, 160
    fr = np.lib.stride_tricks.sliding_window_view(x, win)[::hop] if len(x) >= win else x[None, :]
    fe = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12)
    noise, speech = np.percentile(fe, 10), np.percentile(fe, 95)
    voiced = fe > max(speech - 25, noise + 6)
    spec = np.abs(np.fft.rfft(fr[voiced] * np.hanning(win), axis=1)) ** 2 if voiced.any() else np.zeros((1, win // 2 + 1))
    p, f = spec.mean(axis=0), np.fft.rfftfreq(win, 1 / 16000)
    return {"dur": len(x) / 16000, "rms_db": float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)),
            "snr_db": float(speech - noise), "silence": float(1 - voiced.mean()), "hf": float(p[f >= 4000].sum() / (p.sum() + 1e-12))}


def q(v, ps=(10, 50, 90)):
    v = sorted(v)
    return {f"p{p}": round(v[min(len(v) - 1, int(p / 100 * len(v)))], 3) for p in ps} | {"mean": round(st.mean(v), 3)}


if __name__ == "__main__":
    main()
