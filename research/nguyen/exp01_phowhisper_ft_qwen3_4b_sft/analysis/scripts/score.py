from __future__ import annotations
import argparse, json, os, sys, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, samples, tools_by_name, initial_state, zaic

EMPTY = (None, "", [], {})


def build_matcher(zt, tools, a):
    tok, canon_s = zt.utils._tokens, zt.utils._canon_scalar

    def tf1(x, y):
        tx, ty = tok(x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)), tok(y if isinstance(y, str) else json.dumps(y, ensure_ascii=False))
        if not tx and not ty: return 1.0
        inter = len(tx & ty)
        if inter == 0: return 0.0
        p, r = inter / len(tx), inter / len(ty)
        return 2 * p * r / (p + r)

    def veq(x, y):
        if isinstance(x, bool) or isinstance(y, bool):
            return x is y or (isinstance(x, bool) and isinstance(y, bool) and x == y)
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            return float(x) == float(y)
        if isinstance(x, str) and isinstance(y, str):
            return canon_s(x) == canon_s(y)
        if isinstance(x, list) and isinstance(y, list):
            if all(not isinstance(v, (dict, list)) for v in x + y):
                return {json.dumps(canon_s(v)) for v in x} == {json.dumps(canon_s(v)) for v in y}
            if len(x) != len(y): return False
            if a.unordered_lists:
                used = [False] * len(y)
                for v in x:
                    k = next((j for j, w in enumerate(y) if not used[j] and veq(v, w)), None)
                    if k is None: return False
                    used[k] = True
                return True
            return all(veq(v, w) for v, w in zip(x, y))
        if isinstance(x, dict) and isinstance(y, dict):
            ks = {k for k, v in x.items() if v not in EMPTY} | {k for k, v in y.items() if v not in EMPTY}
            return all(veq(x.get(k), y.get(k)) for k in ks)
        return x == y

    def pair_score(p, g):

        if p.get("name") != g["name"]: return 0.0
        pa, ga = p.get("arguments") or {}, g.get("arguments") or {}
        if not isinstance(pa, dict): return 0.0
        props = (tools.get(g["name"]) or {}).get("parameters", {}).get("properties", {})
        keys = {k for k, v in ga.items() if v not in EMPTY}
        if not a.gold_keys_only: keys |= {k for k, v in pa.items() if v not in EMPTY}
        fz = []
        for k in keys:
            x, y = pa.get(k), ga.get(k)
            if x in EMPTY or y in EMPTY: return 0.0
            if g["name"] == "sys.ask_missing_info" and k == "params":
                if not (isinstance(x, list) and set(map(str, x)) == set(map(str, y))): return 0.0
            elif props.get(k, {}).get("x-match") == "fuzzy":
                f = tf1(x, y)
                if f < a.fuzzy_thr: return 0.0
                fz.append(f)
            elif not veq(x, y):
                return 0.0
        return (sum(fz) / len(fz) if fz else 1.0) if a.soft else 1.0

    def match(pred, gold):
        S = [[pair_score(p, g) for g in gold] for p in pred]
        if a.ordered:
            n, m = len(pred), len(gold)
            D = [[0.0] * (m + 1) for _ in range(n + 1)]
            for i in range(n):
                for j in range(m):
                    D[i + 1][j + 1] = max(D[i][j + 1], D[i + 1][j], D[i][j] + S[i][j] if S[i][j] > 0 else 0)
            return D[n][m]
        if a.soft:
            pairs = sorted(((S[i][j], i, j) for i in range(len(pred)) for j in range(len(gold)) if S[i][j] > 0), reverse=True)
            ui, uj, tot = set(), set(), 0.0
            for s, i, j in pairs:
                if i not in ui and j not in uj: ui.add(i); uj.add(j); tot += s
            return tot
        mg = {}

        def aug(i, seen):
            for j in range(len(gold)):
                if S[i][j] > 0 and j not in seen:
                    seen.add(j)
                    if j not in mg or aug(mg[j], seen):
                        mg[j] = i; return True
            return False
        return float(sum(aug(i, set()) for i in range(len(pred))))
    return match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission"); ap.add_argument("--split", default="train")
    ap.add_argument("--ids", help="file with one id per line: score only these (validation folds)")
    ap.add_argument("--per-sample", help="write per-sample csv")
    ap.add_argument("--rehash", action="store_true", help="recompute predicted hash by replaying predicted tool_calls")
    ap.add_argument("--ordered", action="store_true"); ap.add_argument("--gold-keys-only", action="store_true")
    ap.add_argument("--soft", action="store_true"); ap.add_argument("--fuzzy-thr", type=float, default=0.5)
    ap.add_argument("--unordered-lists", action="store_true"); ap.add_argument("--literal-empty", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    zt = zaic(a.split); tools = tools_by_name(a.split); match = build_matcher(zt, tools, a)
    gold = {r["id"]: r for r in samples(a.split)}
    sub = {}
    for line in open(a.submission, encoding="utf-8"):
        if line.strip():
            row = json.loads(line); sub[row["id"]] = row
    ids = [l.strip() for l in open(a.ids, encoding="utf-8") if l.strip()] if a.ids else list(gold)
    tot = tot_nohash = 0.0; nh = 0; out = []
    for sid in ids:
        g = gold[sid]; lab = g["label"]; G = lab["tool_calls"]
        init = {k: v for k, v in initial_state(a.split, sid).items() if k != "_meta"}
        gh = zt.state_hash({**init, **lab["final_state"]})
        row = sub.get(sid, {"tool_calls": [], "state_hash": None})
        pred = row.get("tool_calls") or []
        ph = row.get("state_hash")
        if a.rehash or ph is None:
            env = zt.ToolEnv(a.split, sid, root=DATA)
            for c in pred: env.call(c.get("name", ""), c.get("arguments") or {})
            ph = env.get_state_hash()
        hash_ok = ph == gh; nh += hash_ok
        if not G:
            f1 = 1.0 if (not pred and not a.literal_empty) else 0.0
            M = U = 0
        else:
            M = match(pred, G); U = len(pred) - M
            f1 = 0.0 if M == 0 else 2 * (M / (M + U)) * (M / len(G)) / ((M / (M + U)) + (M / len(G)))
        s = f1 if hash_ok else 0.0
        tot += s; tot_nohash += f1
        out.append((sid, len(G), len(pred), M, U, int(hash_ok), round(f1, 4), round(s, 4)))
    n = len(ids)
    res = {"n": n, "score": round(100 * tot / n, 3), "tiebreak_f1_no_hash": round(100 * tot_nohash / n, 3), "hash_acc": round(100 * nh / n, 2)}
    if a.per_sample:
        with open(a.per_sample, "w", encoding="utf-8") as f:
            f.write("id,n_gold,n_pred,M,U,hash_ok,f1,score\n")
            for r in out: f.write(",".join(map(str, r)) + "\n")
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    main()
