from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from make_gain_html import jl, klass, kind, tools_of
from common.scoring import fuzzy_keys, token_f1
from lifemate.lb_score import call_match_lb

M = "log~irs+lam+kem+email+variants+12x4"


if __name__ == "__main__":
    main()
