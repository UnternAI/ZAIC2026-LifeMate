from __future__ import annotations

import argparse
import collections
import hashlib
import json
import zipfile
from pathlib import Path

from ..model import rules as R

HINTS = {"v8.4": R.THINKING_HINT_V8_4, "v8.5": R.THINKING_HINT_V8_5}


def _jl(p: Path):
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def step_status(samples: list[Path]) -> dict[str, bool]:

    out: dict[str, bool] = {}
    for p in samples:
        for s in _jl(p):
            ok = s.get("match_gold") in (True, "True") and not s.get("reasons")
            out[s["key"]] = out.get(s["key"], False) or ok
    return out


def swap_hint(request: dict, old: str, new: str) -> dict:
    content = request["body"]["messages"][0]["content"]
    if not content.endswith(old) or content.count(old) != 1:
        raise ValueError(f"{request['key']}: the system prompt does not end with the expected hint")
    out = json.loads(json.dumps(request))
    out["body"]["messages"][0]["content"] = content[:-len(old)] + new
    return out


if __name__ == "__main__":
    raise SystemExit(main())
