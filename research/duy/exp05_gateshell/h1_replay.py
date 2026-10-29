from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import h1_metrics as H
from compare_ab import boot
from compare_ab2 import load_slices
from gs_common import MAIN_REPO, OUTPUTS, holdout0_ids

from common.env import load_catalog


EXPECT_TOTAL_LOST = 46.08


class Checks:
    def __init__(self):
        self.res: list[dict] = []

    def near(self, name, got, want, tol):
        ok = got is not None and abs(got - want) <= tol
        self.res.append({"check": name, "got": None if got is None else round(got, 4), "want": want, "tol": tol, "ok": bool(ok)})

    def eq(self, name, got, want):
        self.res.append({"check": name, "got": got, "want": want, "ok": got == want})

    @property
    def failed(self):
        return [r for r in self.res if not r["ok"]]


if __name__ == "__main__":
    main()
