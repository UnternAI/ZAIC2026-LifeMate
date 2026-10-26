from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from lifemate.agent import Agent, AgentConfig
from lifemate.asr import build_asr, load_cache, transcribe_split
from lifemate.data import import_tool_env, load_catalog, load_split, read_wav, user_audio_paths
from lifemate.fewshot import FewShotBank


def require_texts(items, texts):
    missing = [(x["id"], p) for x in items for p in user_audio_paths(x)
               if p not in texts or not isinstance(texts[p], str)]
    if missing:
        raise ValueError(f"missing/invalid transcripts for {len(missing)} user audio files (including history); run ASR first")


def item_texts(item, texts, steps):

    require_texts([item], texts)
    out = {p: texts[p] for p in user_audio_paths(item)}
    if steps:
        from lifemate.asr_post import post
        out = {p: post(t, item, steps=steps) for p, t in out.items()}
    return out


def decode_item(asr, item, split_dir, a, app_names):
    paths = user_audio_paths(item)
    arrays = [read_wav(split_dir / p) for p in paths]
    if a.asr_hotwords != "none":
        from lifemate.hotwords import build_hotwords, format_hotwords
        hw = format_hotwords(build_hotwords(item, app_names, mode=a.asr_hotwords,
                                           min_syl=a.asr_hotwords_min_syl, max_n=a.asr_hotwords_max),
                             score=a.asr_hotwords_own_score)
        outputs = asr.transcribe(arrays, hotwords=[hw] * len(paths))
    else:
        outputs = asr.transcribe(arrays)
    if len(outputs) != len(paths):
        raise ValueError("ASR output count does not match user audio count")
    return dict(zip(paths, outputs))


def sample_result(ep):
    return {"id": ep.item["id"], "tool_calls": ep.env.get_tool_calls(), "state_hash": ep.env.get_state_hash()}


if __name__ == "__main__":
    main()
