from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[0] / "src"))
from common.scoring import score_sample
from lifemate.data import load_catalog

DT = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2})")


if __name__ == "__main__":
    main()
