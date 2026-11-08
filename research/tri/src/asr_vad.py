from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lifemate.asr import Gipformer
from lifemate.data import load_split, read_wav

SR = 16000
WINDOW = 512


def speech_spans(vad_model: str, x, min_silence: float, threshold: float, min_speech: float) -> list[tuple[int, int]]:

    import sherpa_onnx
    c = sherpa_onnx.VadModelConfig()
    c.silero_vad.model = vad_model
    c.silero_vad.threshold = threshold
    c.silero_vad.min_silence_duration = min_silence
    c.silero_vad.min_speech_duration = min_speech
    c.silero_vad.window_size = WINDOW
    c.sample_rate = SR
    c.num_threads = 1
    vad = sherpa_onnx.VoiceActivityDetector(c, buffer_size_in_seconds=len(x) / SR + 5)
    for i in range(0, len(x), WINDOW):
        vad.accept_waveform(x[i:i + WINDOW])
    vad.flush()
    out = []
    while not vad.empty():
        s = vad.front
        out.append((s.start, s.start + len(s.samples)))
        vad.pop()
    return out


def pieces(x, spans: list[tuple[int, int]], variant: str, pad: int) -> list:

    if variant == "full" or not spans:
        return [x]
    if variant == "trim":
        return [x[max(0, spans[0][0] - pad):min(len(x), spans[-1][1] + pad)]]
    merged = []
    for s, e in spans:
        s, e = max(0, s - pad), min(len(x), e + pad)
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [x[s:e] for s, e in merged]


if __name__ == "__main__":
    main()
