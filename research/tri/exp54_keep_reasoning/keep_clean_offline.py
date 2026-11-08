import argparse
import json
import statistics as S
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_thinking import measure

ap = argparse.ArgumentParser()
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--keep-tag", required=True)
ap.add_argument("--base-tag", required=True)
ap.add_argument("--budget", type=int, default=1024)
a = ap.parse_args()
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(a.tokenizer)
C = Path(a.cache)
sk = json.load(open(C / a.keep_tag / "rows_log.json", encoding="utf-8"))
sb = json.load(open(C / a.base_tag / "rows_log.json", encoding="utf-8"))
dirty, clean, n_dirty_rounds, n_prior = [], [], 0, 0


def mean(ids, s):
    return round(100 * S.mean(s[i] for i in ids), 2) if ids else None


print(json.dumps(res, ensure_ascii=False, indent=1))
