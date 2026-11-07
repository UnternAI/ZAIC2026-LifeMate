from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lifemate.spoken import to_spoken

UNIT_RATIOS = [10, 100, 1000, 10 ** 6, 60, 3600]


def num_params(tool):

    out = []
    for k, p in (((tool.get("parameters") or {}).get("properties")) or {}).items():
        if p.get("type") in ("integer", "number"):
            out.append((k, None))
        elif p.get("type") == "array" and isinstance(p.get("items"), dict):
            for kk, pp in ((p["items"].get("properties")) or {}).items():
                if pp.get("type") in ("integer", "number"):
                    out.append((k, kk))
    return out


def values(args, path):
    k, kk = path
    v = (args or {}).get(k)
    if kk is None:
        return [v] if v is not None else []
    return [x.get(kk) for x in v if isinstance(x, dict) and x.get(kk) is not None] if isinstance(v, list) else []


def non_num(args, paths):
    nk = {k for k, _ in paths}
    return {k: json.dumps(v, sort_keys=True, ensure_ascii=False) for k, v in (args or {}).items() if k not in nk}


def eqnum(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-9
    except (TypeError, ValueError):
        return a == b


def unit_off(p, g):
    try:
        p, g = float(p), float(g)
    except (TypeError, ValueError):
        return False
    return g != 0 and p != 0 and any(abs(p / g - r) < 1e-6 or abs(g / p - r) < 1e-6 for r in UNIT_RATIOS)


def in_utter(u, v):
    if v is None:
        return False
    t = " " + " ".join(re.findall(r"\w+", u.lower())) + " "
    forms = {str(v)}
    try:
        f = float(v)
        if f == int(f):
            forms.add(str(int(f)))
    except (TypeError, ValueError):
        pass
    for x in list(forms):
        forms.add(to_spoken(x))
    norm = lambda x: " " + " ".join(re.findall(r"\w+", x.lower())) + " "
    return any(norm(x) in t for x in forms if x and norm(x).strip())


if __name__ == "__main__":
    main()
