from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lifemate.data import load_catalog, load_split
from lifemate.native import function_schemas, initial_messages, raw

USER_RE = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.S)


def asr_texts(path: Path) -> dict[str, list[str]]:

    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        full = "".join(t for t, _ in r["segments"])
        out[r["id"]] = [u for u in USER_RE.findall(full) if not u.startswith("<tool_response>")]
    return out


if __name__ == "__main__":
    main()
