from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from common.env import load_catalog, load_samples, zaic_tools
from common.scoring import behaviour

from augment import augment, used_apps
from fmt import DONE, build_messages, call_text, result_text


if __name__ == "__main__":
    main()
