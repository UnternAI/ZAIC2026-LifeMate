import argparse, collections, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "src")]
from lifemate.data import load_catalog, load_jsonl, load_split, user_audio_paths

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True); ap.add_argument("--tag", default="step1_ground")
a = ap.parse_args()
out = HERE / "out"


train_apps = {t.split(".")[0] for t in load_catalog(a.root, "train")}


def parse(s):
    try:
        return json.loads(s)
    except Exception:
        return None


def is_empty_read(res):
    if not isinstance(res, dict) or not res.get("ok"):
        return False
    lists = [v for k, v in res.items() if isinstance(v, list)]
    return bool(lists) and all(len(v) == 0 for v in lists)


rows = []

rows.sort(key=lambda r: r["id"])


latency = None

cnt = collections.Counter(f for r in rows for f in r["flags"])

summary["latency"] = latency

print(json.dumps(summary, ensure_ascii=False))
