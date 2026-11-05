from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


ISO = re.compile(r"^\d{4}-\d\d-\d\d(T\d\d:\d\d)?")


def tokens(s) -> set[str]:
    return set(norm(s).split())


def flat_values(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from flat_values(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from flat_values(v)
    elif obj is not None:
        yield obj


def traced(value, text: str, tool_vals: set[str]) -> str:

    if isinstance(value, (list, dict)):
        vals = list(flat_values(value))
        srcs = {traced(v, text, tool_vals) for v in vals} or {"no"}
        return "user" if srcs == {"user"} else "tool" if "no" not in srcs else "no"
    v = norm(value)
    if not v:
        return "user"
    if v in tool_vals:
        return "tool"
    if v in text:
        return "user"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        n = str(int(value)) if float(value).is_integer() else str(value)
        if re.search(rf"(?<!\d){re.escape(n)}(?!\d)", text.replace(".", "").replace(",", "")):
            return "user"
    tv = tokens(value)
    if tv and len(tv & set(text.split())) / len(tv) >= 0.6:
        return "user"
    return "no"


if __name__ == "__main__":
    main()
