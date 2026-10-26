from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path

from common.env import load_samples, new_env
from common.seed import set_seed


def load_agent(spec: str):
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(mod), cls)()


if __name__ == "__main__":
    main()
