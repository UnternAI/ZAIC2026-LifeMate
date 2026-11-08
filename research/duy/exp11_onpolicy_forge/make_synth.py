from __future__ import annotations

import argparse
import collections
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from common.env import data_root, zaic_tools


OUT = REPO / "outputs" / "duy_exp11"


if __name__ == "__main__":
    main()
