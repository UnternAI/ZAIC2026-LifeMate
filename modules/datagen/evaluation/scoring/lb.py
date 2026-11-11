from __future__ import annotations


def _scored(c, catalog):
    return (
        c.get("name") == "sys.ask_missing_info"
        or catalog.get(c.get("name"), {}).get("kind") == "write"
    )


def call_match_lb(p, g, catalog, token_f1, fuzzy_keys):
    if p.get("name") != g.get("name"):
        return False
    fz = fuzzy_keys(catalog, g["name"])
    pa = p.get("arguments") or {}
    for k, gv in (g.get("arguments") or {}).items():
        if k in fz:
            pv = pa.get(k)
            if pv is None or token_f1(pv, gv) <= 0.6:
                return False
        elif pa.get(k, object()) != gv:
            return False
    return True


def score_sample_lb(pred_calls, pred_hash, gold_calls, gold_hash, catalog) -> float:
    from common.scoring import fuzzy_keys, token_f1

    gs = [c for c in gold_calls if _scored(c, catalog)]
    ps = [c for c in pred_calls if _scored(c, catalog)]
    if not gs:
        return float(not ps and pred_hash == gold_hash)
    if pred_hash != gold_hash:
        return 0.0
    used, m = set(), 0
    for p in ps:
        for j, g in enumerate(gs):
            if j not in used and call_match_lb(p, g, catalog, token_f1, fuzzy_keys):
                used.add(j)
                m += 1
                break
    if not m:
        return 0.0
    pr, rc = m / len(ps), m / len(gs)
    return 2 * pr * rc / (pr + rc)


__all__ = ["score_sample_lb"]
