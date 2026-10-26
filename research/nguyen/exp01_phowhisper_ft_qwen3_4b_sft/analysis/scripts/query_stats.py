import os, sys, json, collections as C
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, samples, tools_by_name, zaic
zt = zaic("train"); fold = zt.utils._fold; R = samples("train"); L = []
for tool in ("contacts.search", "news.search", "podcast_radio.search", "maps.search_place", "library.search"):
    n = inutt = inhist = eqname = 0; ex = []
    for r in R:
        for c, res in zip(r["label"]["tool_calls"], r["label"]["tool_results"]):
            if c["name"] != tool or "query" not in c["arguments"]: continue
            q = fold(c["arguments"]["query"]); n += 1
            if q in fold(r["audio_text"]): inutt += 1
            elif any(q in fold(h.get("audio_text", "") + " " + h.get("text", "")) for h in r["history"]): inhist += 1
            elif len(ex) < 6: ex.append((r["audio_text"][:90], c["arguments"]["query"]))
            if tool == "contacts.search" and any(fold(x.get("name")) == q for x in res.get("contacts", [])): eqname += 1
    L.append(f"{tool}: n={n} query verbatim (folded) in utterance {inutt}, in history {inhist}, elsewhere {n-inutt-inhist}" + (f"; query == a returned contact name: {eqname}" if tool == "contacts.search" else "") + f"\n   non-verbatim e.g. {json.dumps(ex, ensure_ascii=False)}")
nq = sum(1 for r in R for c in r["label"]["tool_calls"] if c["name"] == "contacts.search" and not c["arguments"].get("query"))
L.append(f"contacts.search without query (whole book): {nq}")
open(OUT / "out" / "query_stats.txt", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L))
