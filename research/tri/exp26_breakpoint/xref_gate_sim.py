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


def key(c):
    return c["name"] + json.dumps(c.get("arguments") or {}, sort_keys=True, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--train-cat", required=True)
    ap.add_argument("--value-errors", required=True)
    ap.add_argument("--rows-n", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c = json.load(open(a.train_cat, encoding="utf-8"))
    cat = {t["name"]: t for app in c["apps"] for t in app["tools"]}
    data = {x["id"]: x for x in map(json.loads, filter(str.strip, open(a.train, encoding="utf-8")))}
    rows = {r["id"]: r for r in map(json.loads, open(a.rows_n, encoding="utf-8"))}
    tab, samp, out = Counter(), Counter(), []
    for e in map(json.loads, open(a.value_errors, encoding="utf-8")):
        x = data[e["id"]]

        ctx = json.dumps([x.get("context"), [{k: v for k, v in h.items() if k != "tool_results"} for h in x.get("history") or []]], ensure_ascii=False)
        srcs = []
        for h in x.get("history") or []:
            if h.get("role") == "assistant":
                for hc, hr in zip(h.get("tool_calls") or [], h.get("tool_results") or []):
                    srcs.append((hc["name"].split(".")[0], set(leaves(hr))))
        gold_res = {}
        for gc, gr in zip(x["label"]["tool_calls"], x["label"].get("tool_results") or []):
            if (cat.get(gc["name"]) or {}).get("kind") == "write":
                break
            gold_res.setdefault(key(gc), gr)
        unknown_apps = set()
        for mc in rows[e["id"]]["n_calls"]:
            if (cat.get(mc["name"]) or {}).get("kind") == "write":
                break
            if key(mc) in gold_res:
                srcs.append((mc["name"].split(".")[0], set(leaves(gold_res[key(mc)]))))
            elif (cat.get(mc["name"]) or {}).get("kind") == "read":
                unknown_apps.add(mc["name"].split(".")[0])
        fired_old = fired_new = False
        for d in e["diffs"]:
            if not d.get("xref") or d["pred"] == "<KHONG_CO>":
                continue
            app = str(d["xref"]).split(".")[0]
            g = d.get("nguon_gold") or []
            gcat = "gold_da_thay" if "ket_qua_doc_da_thay" in g else ("gold_trong_read_khong_goi" if "doc_cua_gold" in g else "gold_khong_thay")
            p = d.get("nguon_pred") or []
            old = not any(s in p for s in ("context", "lich_su_noi", "ket_qua_doc_da_thay"))
            vs = leaves(d["pred"])
            apps_with = {ap_ for ap_, s in srcs for v in vs if v in s}
            if old or app in apps_with:
                new = old
                st = "cu_chan" if old else "co_trong_kq_dung_app"
            elif app in unknown_apps:
                new, st = False, "khong_ro"
            elif any(v in ctx for v in vs):
                new, st = False, "trong_context"
            else:
                new, st = True, "moi_chan"
            tab[(gcat, st)] += 1
            fired_old |= old
            fired_new |= new
            out.append({"id": e["id"], "tool": e["tool"], "key": d["key"], "xref": d["xref"], "gold_cat": gcat, "status": st, "pred_apps": sorted(apps_with)})
        if any(d.get("xref") for d in e["diffs"]):
            samp[(e["group"], "cong_cu", fired_old)] += 1
            samp[(e["group"], "cong_moi", fired_new)] += 1
    res = {"theo_tham_so": {f"{g}|{s}": v for (g, s), v in sorted(tab.items())},
           "theo_mau": {f"{g}|{c_}|{'chan' if f else 'khong'}": v for (g, c_, f), v in sorted(samp.items())}, "chi_tiet": out}
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    res.pop("chi_tiet")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
