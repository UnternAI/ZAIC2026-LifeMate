from __future__ import annotations

import argparse
import random
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lifemate.asr import Gipformer
from lifemate.data import load_split, read_wav, user_audio_paths


if __name__ == "__main__":
    main()
