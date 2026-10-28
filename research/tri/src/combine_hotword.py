from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lifemate.textnorm import norm


def choose(plain: str, hot: str, ratio: float) -> tuple[str, bool]:
    return (plain, True) if len(norm(hot)) < ratio * len(norm(plain)) else (hot, False)


if __name__ == "__main__":
    main()
