from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lifemate.asr import load_cache
from lifemate.data import load_split
from lifemate.textnorm import align, key, lenient, norm

REPO = Path(__file__).resolve().parents[2]


if __name__ == "__main__":
    main()
