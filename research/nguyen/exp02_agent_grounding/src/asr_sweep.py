from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import unicodedata
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lifemate.asr import Gipformer
from lifemate.data import load_split, read_wav, user_audio_paths
from lifemate.hotwords import build_hotwords, format_hotwords

REPO = Path(__file__).resolve().parents[2]


def app_names(root: Path, split: str) -> dict[str, str]:
    cat = json.load(open(root / split / f"{split}_tools_catalog.json", encoding="utf-8"))
    return {a["id"]: a.get("name_vi", "") for a in cat["apps"]}


def q(vals, p):
    s = sorted(vals)
    return s[min(len(s) - 1, int(p * len(s)))] if s else 0.0


def _fold(s: str) -> str:
    return " " + " ".join(re.findall(r"\w+", unicodedata.normalize("NFC", s or "").lower())) + " "


if __name__ == "__main__":
    main()
