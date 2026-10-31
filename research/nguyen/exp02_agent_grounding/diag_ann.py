import json, sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
sys.path.insert(0, str(Path(__file__).parent / "src"))
from lifemate.grounding import analyse, is_datetime
root = Path(sys.argv[1]); hold = set(open(sys.argv[2]).read().split())

conf = tot = miss_with_expr = 0; shown = 0
for it in rows:
    if it["id"] in hold:
        continue
    ctx = it["context"]; now = datetime.fromisoformat(ctx["current_time"])
    now = now.replace(tzinfo=ZoneInfo(ctx["timezone"])) if now.tzinfo is None else now
    texts = [h.get("text", "") for h in it.get("history", []) if h.get("role") == "user"] + [it["audio_text"]]
    an = analyse(texts, now)
    ann_by_day = {}
    for s in an["datetimes"]:
        ann_by_day.setdefault(s[:10], set()).add(s)
    for c in it["label"]["tool_calls"]:
        props = (cat.get(c["name"], {}).get("parameters") or {}).get("properties", {})
        for k, v in c["arguments"].items():
            if not (is_datetime(props.get(k, {})) and isinstance(v, str) and len(v) > 10):
                continue
            tot += 1
            if v[:10] in ann_by_day and v not in ann_by_day[v[:10]] and k not in ("end",):
                conf += 1
                if shown < int(sys.argv[3]):
                    shown += 1
                    print("CONFLICT", it["id"], c["name"], k, v, "| ann:", sorted(ann_by_day[v[:10]]), "|", texts[-1][:150])
print(f"datetime args {tot}, conflicting annotation (same day, other time, excl. end) {conf} ({100*conf/tot:.1f}%)")
