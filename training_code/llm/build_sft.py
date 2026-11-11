from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modules.datagen.sft.build import SFT_V75_SHA256_LF; from modules.datagen.sft.build import V7_PRIORITY; from modules.datagen.sft.build import V75_PRIORITY; from modules.datagen.sft.build import apply_layers; from modules.datagen.sft.build import augment_and_dedupe; from modules.datagen.sft.build import drop_lam_copies; from modules.datagen.sft.build import drop_tool; from modules.datagen.sft.build import jl; from modules.datagen.sft.build import load_layers; from modules.datagen.sft.build import token_stats; from modules.datagen.sft.build import validate; from modules.datagen.sft.build import write_rows
from modules.datagen.sft.clean import RULES; from modules.datagen.sft.clean import clean

PRIORITIES = {"v7": V7_PRIORITY, "v75": V75_PRIORITY}


if __name__ == "__main__":
    raise SystemExit(main())
