from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

from asr_eval import evaluate, fmt_row
from lifemate.asr import load_cache
from lifemate.asr_post import post_with_log
from lifemate.data import load_split, user_audio_paths
from lifemate.textnorm import align, key, norm


def error_count(ref: str, hyp: str) -> int:
    return sum(op != "=" for op, _, _ in align(norm(ref), norm(hyp), key))


def change_outcome(ref: str, before: str, after: str) -> str:
    delta = error_count(ref, after) - error_count(ref, before)
    return "helpful" if delta < 0 else "harmful" if delta > 0 else "neutral"


def replacement_counts(ref: str, before: str, replacements: list[tuple[str, str]]) -> Counter:

    counts = Counter()
    for source, target in replacements:
        pattern = r"(?<!\w)" + re.escape(source) + r"(?!\w)"
        if len(list(re.finditer(pattern, before))) != 1:
            counts["unaligned"] += 1
            continue
        candidate, n = re.subn(pattern, lambda _: target, before, count=1)
        if not n:
            counts["unaligned"] += 1
        else:
            counts[change_outcome(ref, before, candidate)] += 1
    return counts


if __name__ == "__main__":
    main()
