from __future__ import annotations

import argparse
import json
import sys
import types
import os
from pathlib import Path

import pytest

from lmgen.asr import (AsrChannelError, CacheChannel, NoiseChannel, NoiseModel, TtsAsrChannel, block_format,
                       fit_noise, value_survival)
from lmgen.asr.base import make_render, speech_modules
from lmgen.asr.noise_fit import calibrate_scale, simulated_wer
from lmgen.schemas.work import Utterance


def toy_model() -> NoiseModel:
    pairs_main = [(t, spoken_noisy(t)) for t in TEXTS * 3]
    return fit_noise(pairs_main, pairs_main, min_occ=2)


def test_zero_scale_is_clean_and_deterministic():
    m = toy_model()
    for t in TEXTS:
        r = NoiseChannel(m, scale=0.0).render(utt(t), [], seed=7)
        assert r.pattern == "none" and r.diff_spans == 0
        from lmgen.asr.base import to_spoken

        assert r.main == to_spoken(t)
        assert block_format(r).status == "pass"
    a = NoiseChannel(m).render(utt(TEXTS[1]), [TEXTS[0]], seed=3)
    assert a == NoiseChannel(m).render(utt(TEXTS[1]), [TEXTS[0]], seed=3)


def test_noise_changes_something_and_block_is_pinned_render():
    m = toy_model()
    us, _, _ = speech_modules()
    seen = set()
    for seed in range(40):
        r = NoiseChannel(m, scale=3.0).render(utt(TEXTS[1]), [TEXTS[2]], seed=seed)
        seen.add(r.pattern)
        b = us.build({"main": r.main, "alt_whisper": r.alt_whisper})
        assert r.block == us.render(b) and r.diff_spans == len(b["slots"])
        assert block_format(r).status == "pass"
    assert seen - {"none"}


def test_tts_channel_off_by_default():
    with pytest.raises(AsrChannelError):
        TtsAsrChannel(None, None, None)
    with pytest.raises(AsrChannelError):
        TtsAsrChannel("some-tts", Path("g"), Path("w"))


def test_calibration_runs():
    m = toy_model()
    s = calibrate_scale(m, TEXTS * 5)
    assert s > 0 and simulated_wer(m, TEXTS, "main", 0.0) == 0.0
