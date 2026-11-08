from __future__ import annotations

import argparse
import collections
import copy
import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import gen_stress as v0
import gen_stress_v1 as v1
from tempo import WD, at, iso, say_day, say_dur, say_time, say_when


def T(rng, s):
    return v0.tail(rng, s)


if __name__ == "__main__":
    main()
