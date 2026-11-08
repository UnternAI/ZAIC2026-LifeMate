from __future__ import annotations

import math
import re
from datetime import datetime, timedelta

from simpleeval import EvalWithCompoundTypes, InvalidExpression


MAX_LEN = 400


def _num(x: float):
    x = round(x, 6)
    return int(x) if x == int(x) else x


CALC_TOOL = "calc"
