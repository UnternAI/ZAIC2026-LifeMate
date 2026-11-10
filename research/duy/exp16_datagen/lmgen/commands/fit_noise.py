from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from lmgen.commands import add_config_arg, config_from_args, user_path


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("fit-noise", help="fit per-hypothesis ASR confusion tables on allowed train ids")
    add_config_arg(p)
    p.add_argument("--out", type=user_path, help="output JSON (default: asr.noise_model from the config)")
    p.add_argument("--max-ngram", type=int, default=3)
    p.add_argument("--min-occ", type=int, default=2)


def _hyp_files(cfg) -> tuple[dict[str, str], dict[str, str]]:

    from lmgen.asr.base import parse_block
    from lmgen.asr.channels import load_cache

    blocks = load_cache(Path(cfg.asr.oof_block_cache)) if cfg.asr.oof_block_cache else {}
    parsed = {a: parse_block(b) for a, b in blocks.items()}
    main = load_cache(Path(cfg.asr.oof_main)) if cfg.asr.oof_main else {a: h["main"] for a, h in parsed.items()}

    alt = load_cache(Path(cfg.asr.oof_alt)) if cfg.asr.oof_alt else {a: h.get("alt_whisper", h["main"]) for a, h in parsed.items()}
    return main, alt


def collect_pairs(samples: list[dict], allowed: frozenset[str], main: dict[str, str], alt: dict[str, str]):

    pm, pa = [], []
    for s in samples:
        if s["id"] not in allowed:
            continue
        turns = [(s["audio"], s["audio_text"])] + [(h["audio"], h["audio_text"]) for h in s.get("history", [])
                                                   if h.get("role") == "user"]
        for audio, text in turns:
            if audio in main:
                pm.append((text, main[audio]))
            if audio in alt:
                pa.append((text, alt[audio]))
    return pm, pa
