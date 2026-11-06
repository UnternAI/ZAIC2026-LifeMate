from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path

from . import phase2 as p2
from . import pilot2
from . import tool_names
from .official_client import OFFICIAL_MODEL, official_from_env
from .phase1 import EXP09, OUT, _jsonl, _write_jsonl, history_filler

FULL = OUT/'full'
MAX_SPEND, MIN_CACHE_HIT = 10.0, 0.30


_TOK = None


def tok_cache():
    global _TOK
    _TOK = _TOK or pilot2.tokenizer()
    return _TOK


if __name__ == '__main__':
    main()
