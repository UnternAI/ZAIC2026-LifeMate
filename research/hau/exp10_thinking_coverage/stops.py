from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import unicodedata

from . import grounding
from . import phase2 as p2
from . import pilot2
from . import tool_names
from .official_client import OFFICIAL_MODEL, official_from_env
from .phase1 import EXP09, OUT, _jsonl, _write_jsonl, history_filler

STOPS = OUT/'stops'
CAP = 128


def plans_more(text):
    return bool(MORE.search(unicodedata.normalize('NFC', text or '')))


if __name__ == '__main__':
    main()
