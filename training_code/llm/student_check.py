from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


THINK_CLOSE = "\n</think>\n\n"
BASE = "unsloth/Qwen3.5-4B"
VOLUME = "zaic-student-check"
HF_CACHE = "hf-cache-zaic"
VLLM = "vllm==0.33.0"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _exists(path: str) -> bool:
    try:
        next(iter(vol.listdir(path.lstrip("/"))), None)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    main()
