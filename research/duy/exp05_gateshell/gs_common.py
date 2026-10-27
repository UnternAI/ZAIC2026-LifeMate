from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _main_repo() -> Path:

    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                             capture_output=True, text=True, check=True).stdout.strip()
        return Path(out).parent
    except Exception:
        return REPO


MAIN_REPO = _main_repo()
HOLDOUT0 = REPO / "configs" / "holdout_0.txt"

for p in (str(REPO), str(EXP02), str(HERE)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import tau2_setup


def holdout0_ids() -> list[str]:
    return HOLDOUT0.read_text().split()
