from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modules.datagen.sft.build import jl
from modules.datagen.sft.layer import make_layer; from modules.datagen.sft.layer import make_layer_v8


if __name__ == "__main__":
    raise SystemExit(main())
