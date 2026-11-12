from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import re
from pathlib import Path

from modules.agent.v75 import prompt as AP
from modules.datagen.agents.prompts import rules as R
from modules.datagen.agents.prompts.router import route_v75pkg, v75pkg_hint, with_speech

ROOT = Path(__file__).resolve().parents[3]
SPEECH_RE = re.compile(r"<user_speech(?: turn=\"history\")?>\n.*?\n</user_speech>", re.S)
DIFF_LINE_RE = re.compile(r"\ndiff: [^\n]*")


def _jl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


if __name__ == "__main__":
    raise SystemExit(main())
