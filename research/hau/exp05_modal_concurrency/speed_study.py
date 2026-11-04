from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import random
import statistics
import sys
import uuid

import benchmark as bench

LEVELS = [1, 4, 8, 12, 14, 15, 16]
CAP, PROMPT_ROWS, WARMUPS = 512, 128, 2
PLANNED_REQUESTS = 720


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as exc:
        print('Speed study error ('+type(exc).__name__+'); values suppressed.', file=sys.stderr)
        raise SystemExit(2)
