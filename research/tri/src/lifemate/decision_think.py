from __future__ import annotations

import re
from datetime import datetime


DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?([+-]\d{2}:\d{2}|Z)?$")
BALANCE_KEYS = ("balance", "available_balance")
MAX_ALT = 2


def _is_id_key(k: str) -> bool:
    return k in ID_KEYS or k.endswith("_id") or k.endswith("_key") or k.endswith("_ref")


def _find(results: list, value: str):

    found = []
    hit = lambda d: isinstance(d, dict) and any(_is_id_key(k) and x == value for k, x in d.items())

    def walk(node, siblings):
        if isinstance(node, dict):
            if hit(node):
                found.append((node, siblings))
            for v in node.values():
                walk(v, None)
        elif isinstance(node, list):
            for el in node:
                walk(el, node)

    for r in results:
        walk(r, None)
    return found[-1] if found else (None, None)


def _obj_id(obj: dict):
    for k, v in obj.items():
        if _is_id_key(k) and isinstance(v, (str, int)):
            return v
    return None
