from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
import build_v7 as B

B.PRI.update({"done_check": 2, "freetext2": 2, "asr_fill": 2, "freetext": 3})


def load_all(dirs):
    out = {}
    for d in dirs:
        for key, (pk, r) in B.load_exp60(d).items():
            if key not in out or B.PRI[pk] < B.PRI[out[key][0]]:
                out[key] = (pk, r)
    return out


if __name__ == "__main__":
    main()
