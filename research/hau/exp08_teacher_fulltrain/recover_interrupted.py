from __future__ import annotations
import argparse
from datetime import datetime, timezone
from pathlib import Path


from .runner import load


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--out', type=Path, required=True); a = p.parse_args()
    print(recover(a.out))
