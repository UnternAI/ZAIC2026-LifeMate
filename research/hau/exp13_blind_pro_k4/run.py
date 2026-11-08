from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random


SRC = OUT/'packet_full'

PER_SUBSET = {'text': 60, 'asr': 40}

PRICE_PEAK = {k: 2 * v for k, v in PRICE_OFFPEAK.items()}
MAX_USD = 0.90
CHUNK_STEPS = 10


if __name__ == '__main__':
    main()
