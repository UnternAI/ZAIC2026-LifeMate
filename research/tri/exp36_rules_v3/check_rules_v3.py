from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lifemate.spoken import to_spoken
from lifemate.textnorm import norm


ISO = re.compile(r"^\d{4}-\d\d-\d\d")


def flat(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from flat(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from flat(v)
    elif obj is not None:
        yield obj


def toks(s) -> list[str]:
    return norm(to_spoken(str(s)))


def is_empty(res) -> bool:

    if isinstance(res, dict):
        if res.get("found") is False or res.get("ok") is False:
            return True
        lists = [v for v in res.values() if isinstance(v, list)]
        return bool(lists) and all(len(v) == 0 for v in lists)
    return isinstance(res, list) and len(res) == 0


if __name__ == "__main__":
    main()
