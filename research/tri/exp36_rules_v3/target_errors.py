import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lifemate.spoken import to_spoken
from lifemate.textnorm import align, norm


READ = re.compile(r"\.(list|get|search|read|recent|guide|status|find|check|query|lookup|forecast|track|balance|history)")


def sig(c):
    return json.dumps([c["name"], c.get("arguments", {})], sort_keys=True, ensure_ascii=False)


def strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict):
        for x in v.values():
            yield from strings(x)
    elif isinstance(v, list):
        for x in v:
            yield from strings(x)


ap = argparse.ArgumentParser()
ap.add_argument("--train", type=Path, required=True)
ap.add_argument("--asr-cache", type=Path, required=True)
ap.add_argument("--scores", type=Path, required=True)
ap.add_argument("--pred-dir", type=Path, required=True)
a = ap.parse_args()

items = {x["id"]: x for x in map(json.loads, open(a.train, encoding="utf-8"))}
asr = {o["audio"]: o["text"] for o in map(json.loads, open(a.asr_cache, encoding="utf-8"))}
S = json.load(open(a.scores, encoding="utf-8"))["score"]


def asr_only(x):
    out = set()
    for p, t in [(h["audio"], h["audio_text"]) for h in x["history"] if h["role"] == "user"] + [(x["audio"], x["audio_text"])]:
        out |= {o[2] for o in align(norm(to_spoken(t)), norm(asr[p]), lambda s: s) if o[0] != "=" and o[2]}
    return out
