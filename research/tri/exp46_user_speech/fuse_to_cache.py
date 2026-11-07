import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("--fuse", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--check")
a = ap.parse_args()
rows = {}

with open(a.out, "w", encoding="utf-8") as f:
    for audio in sorted(rows):
        f.write(json.dumps({"audio": audio, "text": rows[audio]}, ensure_ascii=False) + "\n")
