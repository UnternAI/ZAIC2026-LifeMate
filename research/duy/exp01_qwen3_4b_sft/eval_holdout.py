from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from common.env import load_catalog, load_samples, new_env
from common.scoring import evaluate
from common.seed import set_seed

from agent import SFTAgent


if __name__ == "__main__":
    main()
