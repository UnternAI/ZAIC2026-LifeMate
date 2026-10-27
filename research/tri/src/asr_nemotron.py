from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForRNNT, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lifemate.data import load_split, read_wav


if __name__ == "__main__":
    main()
