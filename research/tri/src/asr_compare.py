from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_eval import ALL_CATS, TURNS, evaluate


if __name__ == "__main__":
    main()
