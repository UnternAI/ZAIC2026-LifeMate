from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(GIP_REPO))


def setup():
    import infer_pytorch as ip
    ip.setup_icefall(ip.DEFAULT_ICEFALL_DIR)
    return ip


def wer_counts(ref: str, hyp: str):
    from lifemate.textnorm import align, key, lenient, norm
    r, h = norm(ref), norm(hyp)
    return (len(r), sum(op != "=" for op, _, _ in align(r, h, key)), sum(op != "=" for op, _, _ in align(r, h, lenient)))


if __name__ == "__main__":
    main()
