from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from authored_select import ASK, derived_kind, md_table


def sha(x: str) -> str:
    return hashlib.sha256(x.encode("utf-8")).hexdigest()


def read_rows(zpath: Path) -> list[dict]:

    out = []
    with zipfile.ZipFile(zpath) as z, z.open(MEMBER) as fh:
        for raw in fh:
            if raw.strip():
                r = json.loads(raw)
                out.append({"id": r["id"], "key": r["key"], "behaviour": r.get("behaviour"), "group": r.get("group")})
    return out


def klass(s: dict) -> str:

    if s["writes"] >= 2 or s["apps"] >= 2:
        return "forced"
    return "ask" if s["ask"] else "single"


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f} %" if b else "n/a"


def shape_ok(s: dict) -> bool:

    try:
        parts = s["shape"].split()
        w = parts[1].rstrip("w")
        a = parts[3]
    except (IndexError, AttributeError):
        return True
    ok_w = s["writes"] >= 3 if w == "3+" else s["writes"] == int(w)
    ok_a = s["apps"] >= 3 if a == "3+" else s["apps"] == int(a)
    return ok_w and ok_a


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
