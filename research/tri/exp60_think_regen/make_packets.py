from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
from analyze_think_gain import param_class
from lifemate.agent import Agent, AgentConfig
from lifemate.asr import load_cache
from lifemate.data import load_catalog, load_split, tools_from_catalog
from lifemate.spoken import to_spoken


NORM = lambda s: " ".join(re.findall(r"\w+", str(s).lower()))


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


if __name__ == "__main__":
    main()
