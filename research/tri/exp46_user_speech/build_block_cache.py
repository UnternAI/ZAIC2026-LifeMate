import argparse
import collections
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--detail", type=Path, required=True)
ap.add_argument("--user-speech-dir", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
sys.path.insert(0, str(a.user_speech_dir))
import user_speech as us

det = json.load(open(a.detail, encoding="utf-8"))
stat = collections.Counter()
with open(a.out, "w", encoding="utf-8") as f:
    for audio in sorted(det):
        x = det[audio]
        assert x["role"] in ("final", "history"), audio
        b = us.build({"main": x["main"], "alt_whisper": x["alt_whisper"]})
        assert us.coverage_ok(b), audio
        stat[(x["role"], bool(b["slots"]))] += 1
        f.write(json.dumps({"audio": audio, "text": us.render(b, history=x["role"] == "history")}, ensure_ascii=False) + "\n")
