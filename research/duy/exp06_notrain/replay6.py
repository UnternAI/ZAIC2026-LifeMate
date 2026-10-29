from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from harness6 import Ext, GatedEnvironment6, L
from tau2.data_model.message import ToolCall
from common.env import load_catalog, load_samples, new_env
from common.scoring import evaluate


if __name__ == "__main__":
    main()
