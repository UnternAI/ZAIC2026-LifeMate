import json, re, sys, collections
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent));
import ctxmgr
from lifemate.vi_normalize import annotate, render_hints

L = lambda p: {r["id"]: r for r in map(json.loads, open(p))}

tags = {}


fl = collections.defaultdict(lambda: [0, 0])
dupfl = collections.defaultdict(lambda: [0, 0])

print("E flag (any) by (gold behaviour, outcome):")
for k, v in sorted(fl.items()): print(" ", k, f"{v[0]}/{v[1]}", " dup-name:", f"{dupfl[k][0]}/{dupfl[k][1]}")


def gold_vals(calls):
    vals = []
    for c in calls:
        for k, v in (c.get("arguments") or {}).items():
            if isinstance(v, str) and re.match(r"\d{4}-\d\d-\d\d", v): vals.append(v[:10]); vals.append(v[11:16]) if len(v) > 15 else None
            elif isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 11: vals.append(str(int(v)))
            elif isinstance(v, str) and re.fullmatch(r"\d{9,11}", v): vals.append(v)
    return [x for x in vals if x]
cov = collections.Counter(); covf = collections.Counter()
for i, s in sy.items():
    ctx = s["context"]; now = ctx["current_time"]; q = s["audio_text"]
    txt = render_hints(annotate(q, now), 40) + "\n" + ctxmgr.time_plus(now, "")
    gv = gold_vals(s["label"]["tool_calls"])
    if not gv: continue

    hit = sum(v in txt for v in gv)
    grp = "fail_time/number" if (i in tags and tags[i][0] in ("NUMBER_WORDS", "DATE_MISUSE", "TIME_ARITH", "TIME_VALUE")) else ("fail_other" if bs[i]["lb"] < 1 else "pass")
    cov[grp] += 1; covf[grp] += hit / len(gv)

for g in cov: print(" ", g, cov[g], round(covf[g] / cov[g], 3))


n = lost = 0
for i, s in sy.items():
    c = ctxmgr.clauses(s["audio_text"]);
    if i in tags and tags[i][0] in ("LOST_REMAINING", "ELSE_DROPPED"):
        lost += 1; print("  LOST sample", i, "clauses:", len(c))
print("L: clause lists with >=2 clauses on all 377:", sum(len(ctxmgr.clauses(s["audio_text"])) >= 2 for s in sy.values()))
