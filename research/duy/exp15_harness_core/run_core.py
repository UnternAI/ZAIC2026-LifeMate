from __future__ import annotations

import argparse
import hashlib
import inspect
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def check_pin(agent_mod) -> None:
    for f, want in PINNED.items():
        got = hashlib.sha1(inspect.getsource(getattr(agent_mod.Agent, f)).encode()).hexdigest()[:12]
        if got != want:
            raise SystemExit(f"tri Agent.{f} changed ({got} != {want}): re-port core/agent.py before running")


if __name__ == "__main__":
    main()
