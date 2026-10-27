from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lifemate.textnorm import norm


def diff_ops(ref, hyp):
    r, h = norm(ref), norm(hyp)
    return [(tag, " ".join(r[i1:i2]), " ".join(h[j1:j2]))
            for tag, i1, i2, j1, j2 in SequenceMatcher(None, r, h, autojunk=False).get_opcodes() if tag != "equal"]


if __name__ == "__main__":
    main()
