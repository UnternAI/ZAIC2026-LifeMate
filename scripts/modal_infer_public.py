from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


BASE = "unsloth/Qwen3.5-4B"

VLLM = "vllm==0.33.0"


if __name__ == "__main__":
    raise SystemExit(main())
