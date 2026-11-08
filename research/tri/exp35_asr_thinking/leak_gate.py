import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lifemate.textnorm import norm

import unicodedata


def toneless(w: str) -> str:
    return unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFD", w) if c not in TONES))


def ctx_tokens(body: dict) -> set:
    parts = []
    for m in body["messages"]:
        parts.append(m.get("content") or "")
        for c in m.get("tool_calls") or []:
            parts.append(c["function"]["arguments"])
    for t in body.get("tools", []):
        parts.append(json.dumps(t, ensure_ascii=False))
    return set(norm(" ".join(parts)))


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--packet", type=Path, required=True)
ap.add_argument("--thinking", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()

gold_only = {}

bodies = {}


n = kept = 0
rej = []


for k, why in rej[:20]:
    print("  ", k, why)
