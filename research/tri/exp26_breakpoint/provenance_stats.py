from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter, defaultdict

ASK = "sys.ask_missing_info"


def norm(x):
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return f"{x:g}"
    return fold(x)


def leaves(v):
    if isinstance(v, list):
        return [x for e in v for x in leaves(e)]
    if isinstance(v, dict):
        return [x for e in v.values() for x in leaves(e)]
    n = norm(v)
    return [] if n in (None, "") else [n]


def load_cat(path):
    c = json.load(open(path, encoding="utf-8"))
    return {t["name"]: t for app in c["apps"] for t in app["tools"]}


def props(cat, name):
    return ((cat.get(name) or {}).get("parameters") or {}).get("properties") or {}


def in_text(n: str, text: str) -> bool:
    if not n or not text:
        return False
    if n.replace(".", "", 1).isdigit():
        return n in text.replace(",", " ").replace(".", " . ").split() or f" {n} " in f" {text} "
    return n in text


def analyse(x, cat):

    calls = x["label"]["tool_calls"] or []
    results = x["label"].get("tool_results") or [None] * len(calls)
    hist = x.get("history") or []
    utt = fold(x.get("audio_text") or "")
    hutt = fold(" ".join(h.get("audio_text") or "" for h in hist if h.get("role") == "user"))
    ctx = fold(json.dumps(x.get("context") or {}, ensure_ascii=False))
    hres = set()
    for h in hist:
        if h.get("role") == "assistant":
            for r in h.get("tool_results") or []:
                hres.update(leaves(r))
    res_sets = [set(leaves(r)) for r in results]
    depth = [0] * len(calls)
    out, n_short = [], 0
    reads_before_first_write, seen_write = 0, False
    for j, c in enumerate(calls):
        if c["name"] == ASK:
            continue
        kind = (cat.get(c["name"]) or {}).get("kind")
        pr = props(cat, c["name"])
        for k, v in (c.get("arguments") or {}).items():
            fuzzy = (pr.get(k) or {}).get("x-match") == "fuzzy"
            xref = bool((pr.get(k) or {}).get("x-ref"))
            for n in leaves(v):
                r = next((i for i in range(j - 1, -1, -1) if n in res_sets[i]), None)
                if r is not None and not (in_text(n, utt) or in_text(n, hutt)):
                    depth[j] = max(depth[j], 1 + depth[r])
                if kind != "write" or fuzzy:
                    continue
                if len(n) < 3:
                    n_short += 1
                    continue
                u, uh, h = in_text(n, utt), in_text(n, hutt), n in hres
                if r is not None and not (u or uh):
                    s = "doc_luot_nay"
                elif h and r is None and not (u or uh):
                    s = "doc_luot_truoc"
                elif (r is not None or h) and (u or uh):
                    s = "noi_va_doc"
                elif u:
                    s = "cau_noi"
                elif uh:
                    s = "noi_luot_truoc"
                elif in_text(n, ctx):
                    s = "context"
                else:
                    s = "khong_thay"
                out.append((s, xref))
        if kind == "write":
            seen_write = True
        elif not seen_write:
            reads_before_first_write += 1
    writes = [j for j, c in enumerate(calls) if (cat.get(c["name"]) or {}).get("kind") == "write"]
    return out, n_short, (max(depth[j] for j in writes) if writes else None), reads_before_first_write, bool(writes)


def summarise(rows, cat_of):
    src, src_x, depth, reads, n_short = Counter(), Counter(), Counter(), Counter(), 0
    n_act, n_rows, any_read_src, any_hist_src = 0, 0, 0, 0
    for x in rows:
        n_rows += 1
        out, ns, d, rb, has_w = analyse(x, cat_of(x))
        n_short += ns
        if not has_w:
            continue
        n_act += 1
        depth[min(d, 3)] += 1
        reads[min(rb, 3)] += 1
        for s, xr in out:
            src[s] += 1
            if xr:
                src_x[s] += 1
        any_read_src += any(s == "doc_luot_nay" for s, _ in out)
        any_hist_src += any(s == "doc_luot_truoc" for s, _ in out)
    pct = lambda c: {k: round(100 * c[k] / max(1, sum(c.values())), 1) for k in SRC if k in c}
    return {"n_dong": n_rows, "n_co_write": n_act, "n_gia_tri": sum(src.values()), "n_gia_tri_ngan": n_short,
            "nguon_%": pct(src), "nguon_xref_%": pct(src_x), "n_xref": sum(src_x.values()),
            "mau_co_gia_tri_tu_doc_luot_nay_%": round(100 * any_read_src / max(1, n_act), 1),
            "mau_co_gia_tri_tu_luot_truoc_%": round(100 * any_hist_src / max(1, n_act), 1),
            "do_sau_chuoi_write_%": {("3+" if k == 3 else str(k)): round(100 * v / max(1, n_act), 1) for k, v in sorted(depth.items())},
            "so_read_truoc_write_dau_%": {("3+" if k == 3 else str(k)): round(100 * v / max(1, n_act), 1) for k, v in sorted(reads.items())}}


if __name__ == "__main__":
    main()
