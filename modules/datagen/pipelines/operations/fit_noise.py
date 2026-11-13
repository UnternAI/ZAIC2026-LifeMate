from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from modules.datagen.pipelines.operations import config_from_args


def _hyp_files(cfg) -> tuple[dict[str, str], dict[str, str]]:

    from modules.datagen.sources.asr.base import parse_block
    from modules.datagen.sources.asr.channels import load_cache

    blocks = (
        load_cache(Path(cfg.asr.oof_block_cache)) if cfg.asr.oof_block_cache else {}
    )
    parsed = {a: parse_block(b) for a, b in blocks.items()}
    main = (
        load_cache(Path(cfg.asr.oof_main))
        if cfg.asr.oof_main
        else {a: h["main"] for a, h in parsed.items()}
    )

    alt = (
        load_cache(Path(cfg.asr.oof_alt))
        if cfg.asr.oof_alt
        else {a: h.get("alt_whisper", h["main"]) for a, h in parsed.items()}
    )
    return main, alt


def collect_pairs(
    samples: list[dict],
    allowed: frozenset[str],
    main: dict[str, str],
    alt: dict[str, str],
):

    pm, pa = [], []
    for s in samples:
        if s["id"] not in allowed:
            continue
        turns = [(s["audio"], s["audio_text"])] + [
            (h["audio"], h["audio_text"])
            for h in s.get("history", [])
            if h.get("role") == "user"
        ]
        for audio, text in turns:
            if audio in main:
                pm.append((text, main[audio]))
            if audio in alt:
                pa.append((text, alt[audio]))
    return pm, pa


def collect_triples(samples: list[dict], allowed: frozenset[str], blocks: dict[str, str]):

    from modules.datagen.sources.asr.base import HISTORY_HEAD
    from modules.datagen.sources.asr.base import parse_block

    out, seen = [], set()
    for s in samples:
        if s["id"] not in allowed:
            continue
        turns = [(s["audio"], s["audio_text"])] + [
            (h["audio"], h["audio_text"]) for h in s.get("history", []) if h.get("role") == "user"
        ]
        for audio, text in turns:
            block = blocks.get(audio)
            if block is None or audio in seen or block.startswith(HISTORY_HEAD):
                continue
            seen.add(audio)
            hyps = parse_block(block)
            out.append((text, hyps["main"], hyps.get("alt_whisper", hyps["main"])))
    return out
