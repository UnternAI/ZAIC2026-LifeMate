from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from make_packets import Agent, AgentConfig, behaviour, load_catalog, steps, to_openai, to_spoken
import importlib.util


P66 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P66)

sys.path.insert(0, str(HERE.parent / "src"))
from lifemate.data import tools_from_catalog


if __name__ == "__main__":
    main()
