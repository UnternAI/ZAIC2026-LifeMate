from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
import wave
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lifemate.asr import load_cache
from lifemate.data import load_split
from lifemate.textnorm import align, key, lenient, norm

REPO = Path(__file__).resolve().parents[2]


VI_SYLLABLE = re.compile(r"(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdghklmnprstvx])?[aeiouy]{1,3}(ch|ng|nh|[cmnpt])?")


def _lk(vocab):
    return {lenient(v) for v in vocab} | set(vocab)


CAT_KEYS = {c: _lk(v) for c, v in CATS.items()}
INS_KEYS = {c: _lk(v) for c, v in INSERT_CRIT.items()}


def context_tokens(item: dict) -> set[str]:

    parts = [json.dumps(item.get("context", {}).get("user_profile", {}), ensure_ascii=False)]
    for h in item.get("history", []):
        if h.get("role") == "assistant":
            parts.append(h.get("text", ""))
            parts.append(json.dumps(h.get("tool_results", []), ensure_ascii=False))
    return set(re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", " ".join(parts)).lower()))


TURNS = ("final", "all")


def _audio_hours(root: Path, items: list[dict]) -> tuple[int, float]:
    n, sec = 0, 0.0
    for x in items:
        for _, a, _ in _turns(x):
            with wave.open(str(root / "train" / a), "rb") as w:
                sec += w.getnframes() / w.getframerate()
            n += 1
    return n, sec / 3600


if __name__ == "__main__":
    main()
