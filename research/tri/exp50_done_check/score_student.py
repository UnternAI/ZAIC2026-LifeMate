import argparse
import collections
import json
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--packet", type=Path, required=True)
ap.add_argument("--raw", type=Path, required=True)
ap.add_argument("--out-dir", type=Path, required=True)
a = ap.parse_args()
CALL = re.compile(r"<function=([^>\n]+)>")

a.out_dir.mkdir(parents=True, exist_ok=True)
raw = collections.defaultdict(dict)
for o in map(json.loads, open(a.raw, encoding="utf-8")):
    raw[o["arm"]][o["key"]] = o
res, C = {}, collections.defaultdict(list)


(a.out_dir / "student_report.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1))
