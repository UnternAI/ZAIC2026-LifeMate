import itertools, json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textnorm import spoken_numbers

root, man, out = sys.argv[1], sys.argv[2], sys.argv[3]
frac = float(sys.argv[sys.argv.index("--val-frac") + 1]) if "--val-frac" in sys.argv else 0.15
os.makedirs(out, exist_ok=True)

items = [json.loads(l) for l in open(man, encoding="utf-8")]
persona = lambda it: (rows[it["sample"]]["context"].get("user_profile") or {}).get("name") or "?"
cnt = collections.Counter(persona(it) for it in items)
target = frac * len(items)
best = min(itertools.combinations(sorted(cnt), 3), key=lambda c: (abs(sum(cnt[p] for p in c) - target), c))
val_p = set(best)
changed = 0
splits = {"train": [], "val": []}

json.dump(summary, open(os.path.join(out, "split_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False))
