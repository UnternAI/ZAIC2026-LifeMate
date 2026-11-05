from __future__ import annotations

import argparse
import json
from collections import Counter


def leaves(v):
    if isinstance(v, list):
        return [x for e in v for x in leaves(e)]
    if isinstance(v, dict):
        return [x for e in v.values() for x in leaves(e)]
    return [] if isinstance(v, bool) or v is None else [json.dumps(v, ensure_ascii=False)]


def check(x, cat, tab, detail):
    hist = []
    for h in x.get("history") or []:
        if h.get("role") == "assistant":
            for c, r in zip(h.get("tool_calls") or [], h.get("tool_results") or []):
                hist.append((c["name"].split(".")[0], set(leaves(r))))
    calls = x["label"]["tool_calls"] or []
    results = x["label"].get("tool_results") or [None] * len(calls)
    cur = []
    for c, r in zip(calls, results):
        props = ((cat.get(c["name"]) or {}).get("parameters") or {}).get("properties") or {}
        if (cat.get(c["name"]) or {}).get("kind") == "write":
            for k, v in (c.get("arguments") or {}).items():
                xr = (props.get(k) or {}).get("x-ref")
                if not xr:
                    continue
                app = str(xr).split(".")[0]
                for n in leaves(v):
                    srcs = [a for a, s in hist + cur if n in s]
                    if app in srcs:
                        t = "app_dung"
                    elif srcs:
                        t = "chi_app_khac"
                        detail[(c["name"], k, xr, ",".join(sorted(set(srcs))))] += 1
                    else:
                        t = "ngoai_kq"
                    tab[t] += 1
        cur.append((c["name"].split(".")[0], set(leaves(r))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--train-cat", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c = json.load(open(a.train_cat, encoding="utf-8"))
    cat = {t["name"]: t for app in c["apps"] for t in app["tools"]}
    data = {x["id"]: x for x in map(json.loads, filter(str.strip, open(a.train, encoding="utf-8")))}
    split = json.load(open(a.split, encoding="utf-8"))
    hold = set(open(a.holdout).read().split())
    groups = {"train_tru_holdout": [i for i in data if i not in hold], "h26_train": split["train"], "h26_app_da_co": split["seen"], "h26_app_moi": split["unseen"]}
    res = {}
    for g, ids in groups.items():
        tab, detail = Counter(), Counter()
        for i in ids:
            check(data[i], cat, tab, detail)
        res[g] = {"dem": dict(tab), "chi_app_khac_theo_tool": {" | ".join(k): v for k, v in detail.most_common()}}
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
