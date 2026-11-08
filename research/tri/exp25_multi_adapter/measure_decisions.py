import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lifemate.textnorm import int_words, norm

root, hold = Path(sys.argv[1]), set(open(sys.argv[2]).read().split())
asr = {r["audio"]: r["text"] for r in map(json.loads, open(sys.argv[3], encoding="utf-8"))} if len(sys.argv) > 3 else {}

DT = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")
D = re.compile(r"^\d{4}-\d{2}-\d{2}$")
T = re.compile(r"^\d{1,2}:\d{2}(:\d{2})?$")


def walk(x):
    if isinstance(x, dict):
        yield x
        for v in x.values():
            yield from walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from walk(v)


def scalars(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from scalars(v)
    elif isinstance(x, list):
        for v in x:
            yield from scalars(v)
    else:
        yield x


ID, DTS, NUM, TXT, ENUM, STEP = Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
cands, tools_avail, delta_mins, day_offs = Counter(), Counter(), Counter(), Counter()


show("Enum", ENUM)
