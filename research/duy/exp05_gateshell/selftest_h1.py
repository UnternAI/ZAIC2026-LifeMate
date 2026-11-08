from __future__ import annotations

import contextlib
import io
import random
import sys

import gs_common
import h1_metrics as H
import scorer2 as S2

import common.scoring as C

ASK = H.ASK
KINDS = H.kinds_from_catalog(CAT)
call = lambda n, **a: {"name": n, "arguments": a}


def near(a, b, tol=1e-6):
    assert abs(a - b) <= tol, (a, b)
