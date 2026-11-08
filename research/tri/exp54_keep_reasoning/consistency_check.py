from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

DT = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2})")


def has(text, forms):
    return any(f and f in text for f in forms)


if __name__ == "__main__":
    main()
