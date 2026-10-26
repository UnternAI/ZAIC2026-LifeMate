import os, sys, json, random, collections as C
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, samples, tools_by_name
R = samples("train"); T = tools_by_name("train"); random.seed(3)
L = []; why = C.Counter(); ex = C.defaultdict(list); pos = C.Counter(); multi_params = C.Counter()
for r in R:
    calls, res = r["label"]["tool_calls"], r["label"]["tool_results"]
    for i, c in enumerate(calls):
        if c["name"] != "sys.ask_missing_info": continue
        pos["last" if i == len(calls) - 1 else "not_last"] += 1
        multi_params[len(c["arguments"]["params"])] += 1
        tgt = c["arguments"]["tool_name"]; app = tgt.split(".")[0]
        prev = [(calls[j]["name"], res[j]) for j in range(i) if T[calls[j]["name"]]["kind"] == "read"]
        lk = [(n, x) for n, x in prev if n == "contacts.search" or n.startswith(app + ".")]
        if lk:
            n, x = lk[-1]
            lists = [v for k, v in x.items() if isinstance(v, list)]
            k = len(lists[0]) if lists else None
            reason = f"lookup {n} returned {'0' if k == 0 else ('1' if k == 1 else ('>1' if k else '?'))} item(s)"
        else:
            reason = "no lookup: value simply not stated (or not resolvable)"
        if tgt not in {t for a in r["context"]["installed_apps"].values() for t in a["tools"]}: reason = "target tool NOT installed"
        key = f"{reason} | {c['arguments']['params']}"
        why[reason] += 1
        if len(ex[reason]) < 4: ex[reason].append((r["id"], r["audio_text"][:120], [cc["name"] for cc in calls], c["arguments"]))
L.append("position of ask in the call list: " + json.dumps(dict(pos)) + "; #params per ask: " + json.dumps(dict(multi_params)))
for k, v in why.most_common():
    L.append(f"\n{v:4d}  {k}")
    for e in ex[k]: L.append(f"      {json.dumps(e, ensure_ascii=False)}")

L.append("\nask target tool_name x params (top 30): " + json.dumps(C.Counter(f"{c['arguments']['tool_name']}:{','.join(c['arguments']['params'])}" for r in R for c in r['label']['tool_calls'] if c['name']=='sys.ask_missing_info').most_common(30), ensure_ascii=False))

co = C.Counter(("with_write" if any(T[c['name']]['kind']=='write' for c in r['label']['tool_calls']) else "no_write") for r in R if any(c['name']=='sys.ask_missing_info' for c in r['label']['tool_calls']))
L.append("ask samples with/without other writes: " + json.dumps(dict(co)))
open(OUT / "out" / "ask_stats.txt", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L))
