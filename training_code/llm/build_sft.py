from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modules.datagen.sft.build import (
    SFT_V75_SHA256_LF, V7_PRIORITY, V75_PRIORITY, apply_layers, augment_and_dedupe, drop_lam_copies, drop_tool, jl, load_layers,
    token_stats, validate, write_rows,
)
from modules.datagen.sft.clean import RULES, clean

PRIORITIES = {"v7": V7_PRIORITY, "v75": V75_PRIORITY}


if __name__ == "__main__":
    raise SystemExit(main())
