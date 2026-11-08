from __future__ import annotations

import argparse
import html
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lifemate.data import load_catalog, load_split, read_wav
from lifemate.speech_verify import SpeechVerifier, _fold, candidates_from_result, hotword_list
from lifemate.textnorm import align, key, norm

REPO = Path(__file__).resolve().parents[2]


def errors(ref, hyp):
    return sum(op != "=" for op, _, _ in align(ref.split(), hyp.split(), key))


if __name__ == "__main__":
    main()
