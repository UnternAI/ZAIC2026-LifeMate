from __future__ import annotations

import collections
import re
import unicodedata


NOISE = re.compile(r"\S*\d\S*|[^\w\s]")


def shares(chosen: dict, kind_of: dict) -> dict[str, tuple[str, float, int]]:

    by_kind = collections.defaultdict(collections.Counter)
    for key, thinking in chosen.items():
        by_kind[kind_of[key]][closing_key(thinking)] += 1
    out = {}
    for kind, c in by_kind.items():
        n = sum(c.values())
        top, v = c.most_common(1)[0]
        out[kind] = (top, v / n, n)
    return out
