from __future__ import annotations

import random
from datetime import datetime, timedelta

SOURCES = ("train", "synth")
UTT_KINDS = ("clean", "asr")
PREFIX_KINDS = ("gold", "on_policy")
MAX_ANCHOR_DELTA = 180


def check_on_policy_prefix(writes_done: list[dict], gold_writes: list[dict]) -> bool:

    if len(writes_done) > len(gold_writes):
        return False
    return all(a["name"] == b["name"] and a.get("arguments") == b.get("arguments") for a, b in zip(writes_done, gold_writes))


def shuffled_candidates(example_id: str, cands: list[dict]) -> list[dict]:

    out = sorted(cands, key=lambda c: str(c["id"]))
    random.Random(example_id).shuffle(out)
    return out


def _scalars(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _scalars(v)
    elif isinstance(x, list):
        for v in x:
            yield from _scalars(v)
    elif x is not None:
        yield str(x)


def _tz(s: str) -> str:
    return s[19:] if len(s) > 19 else ""


if __name__ == "__main__":
    _selftest()
