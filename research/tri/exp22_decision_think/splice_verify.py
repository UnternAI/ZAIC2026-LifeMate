import json
import re
import sys
from collections import Counter

TR = re.compile(r"(<tool_response>\n)(.*?)(\n</tool_response>)", re.S)
VER = "<function=speech.verify>"


def verify_results(segs):
    return [(i + 1, TR.search(segs[i + 1][0])) for i, (t, l) in enumerate(segs) if l and VER in t]


orig = {r["id"]: r for r in map(json.loads, open(sys.argv[1], encoding="utf-8"))}
st, out = Counter(), []

open(sys.argv[3], "w", encoding="utf-8").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
print(dict(st))
