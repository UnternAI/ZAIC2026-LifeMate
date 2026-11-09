from __future__ import annotations

import argparse
import collections
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
from make_fill_packets import sft_index
from make_packets import Agent, AgentConfig, behaviour, load_cache, load_catalog, load_split, steps, to_openai, to_spoken


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
