from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import unicodedata


def tone_canonical(word):

    chars = unicodedata.normalize('NFD', word)
    tones = [c for c in chars if c in TONES]
    return unicodedata.normalize('NFC', ''.join(c for c in chars if c not in TONES)) + ''.join(tones)


def leaks(reasoning, gold_only, ctx, norm):
    raw = (set(gold_only) - NUM_WORDS) & set(norm(reasoning))
    raw -= ctx
    ctx_canon = {tone_canonical(w) for w in ctx}
    return sorted(w for w in raw if w not in FILLERS and tone_canonical(w) not in ctx_canon)


if __name__ == '__main__':
    main()
