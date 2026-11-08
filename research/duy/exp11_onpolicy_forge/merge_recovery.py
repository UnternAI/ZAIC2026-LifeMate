from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

O = Path(__file__).resolve().parents[2] / "outputs" / "duy_exp11"


def jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


API_NAME_RE = re.compile(r"\b([a-z][a-z0-9_]*?)__([a-z][a-z0-9_]*)\b")


if __name__ == "__main__":
    main()
