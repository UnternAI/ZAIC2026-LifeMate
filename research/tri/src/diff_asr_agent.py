from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_eval import _turns, utt_metrics
from common.scoring import evaluate
from lifemate.data import load_split
from lifemate.textnorm import norm


if __name__ == "__main__":
    main()
