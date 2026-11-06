from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path

from . import grounding
from . import phase2 as p2
from . import pilot2
from . import provenance
from . import tool_names
from .official_client import OFFICIAL_MODEL, official_from_env
from .phase1 import EXP09, OUT, _jsonl, _write_jsonl, history_filler

REGEN = OUT/'regen'


if __name__ == '__main__':
    main()
