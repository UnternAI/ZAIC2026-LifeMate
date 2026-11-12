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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--variants", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dev-ids", type=Path)
    ap.add_argument("--holdout", type=Path, default=ROOT / "configs" / "holdout_0.txt")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    dev = set(a.dev_ids.read_text(encoding="utf-8").split()) if a.dev_ids else set()
    hold = set(a.holdout.read_text(encoding="utf-8").split())
    if a.self_test:
        self_test(a.base, a.variants[0])
    meta = build(a.base, a.variants, a.out, dev, hold)
    print(json.dumps({k: meta[k] for k in ("n_requests", "stats", "switch")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
