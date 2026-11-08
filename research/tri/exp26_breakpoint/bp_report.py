from __future__ import annotations

import json
from collections import Counter, defaultdict


def _mean(xs):
    return round(100 * sum(xs) / len(xs), 2) if xs else None


def _ci(d, seed=0):
    import numpy as np
    d = np.array(d, dtype=float)
    if not len(d):
        return None
    rng = np.random.default_rng(seed)
    b = [100 * d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return [round(float(np.percentile(b, 2.5)), 2), round(float(np.percentile(b, 97.5)), 2)]


def _block(rows):
    if not rows:
        return {"n": 0}
    n, o, g = [r["N"]["lb"] for r in rows], [r["O"]["lb"] for r in rows], [r["G"]["lb"] for r in rows]
    return {"n": len(rows), "N": _mean(n), "O": _mean(o), "G": _mean(g), "O_tru_N": round(_mean(o) - _mean(n), 2), "ci95": _ci([a - b for a, b in zip(o, n)]),
            "N_local": _mean([r["N"]["local"] for r in rows]), "N_hash_dung": _mean([r["N"]["hash_ok"] for r in rows]), "N_diem_tuyet_doi": _mean([r["N"]["lb"] == 1 for r in rows])}


def _bucket(k):
    return "0" if k == 0 else ("1" if k == 1 else ("2" if k == 2 else "3+"))


def report(path: str) -> dict:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    out = {"tong": _block(rows)}
    for g in ("app_da_co", "app_moi"):
        sub = [r for r in rows if r["group"] == g]
        res = _block(sub)
        res["theo_hanh_vi"] = {b: _block([r for r in sub if r["behaviour"] == b]) for b in ("act", "ask", "empty")}
        res["theo_so_call_cham"] = {k: _block([r for r in sub if _bucket(r["n_scored"]) == k]) for k in ("0", "1", "2", "3+")}
        res["tu_2_call"] = _block([r for r in sub if r["n_scored"] >= 2])
        bp = [r for r in sub if r["bp"]]
        fail = [r for r in sub if r["N"]["lb"] < 1]
        lost = defaultdict(float)
        for r in sub:
            t = r["bp"]["type"] if r["bp"] else ("khong_gay_diem_thap" if r["N"]["lb"] < 1 else "dung")
            lost[t] += 1 - r["N"]["lb"]
        res["so_mau_co_diem_gay"] = len(bp)
        res["mau_chua_tuyet_doi"] = len(fail)
        res["loai_gay"] = dict(Counter(r["bp"]["type"] for r in bp).most_common())
        res["diem_mat_theo_loai"] = {k: round(100 * v / len(sub), 2) for k, v in sorted(lost.items(), key=lambda kv: -kv[1]) if v}
        res["tham_so_lech"] = dict(Counter(r["bp"]["arg_kind"] for r in bp if r["bp"]["arg_kind"]).most_common())
        res["so_ghi_dung_truoc_gay"] = dict(sorted(Counter(min(r["bp"]["n_ghi_dung_truoc"], 3) for r in bp).items()))
        res["trang_thai_gay"] = {"prefix_dung_thu_tu_gold": sum(r["bp"]["prefix_dung_thu_tu_gold"] for r in bp), "prefix_chi_gom_call_gold": sum(r["bp"]["prefix_trong_gold"] for r in bp),
                                 "prefix_lech_gold": sum(not r["bp"]["prefix_trong_gold"] for r in bp)}
        multi = [r for r in bp if r["n_scored"] >= 2]
        res["tu_2_call_co_gay"] = {"n": len(multi), "hash_dung_sau_1_buoc": sum(r["O"]["hash_ok"] for r in multi), "hash_dung_khi_thay_het": sum(r["G"]["hash_ok"] for r in multi)}
        res["G_hash_dung_tren_mau_gay"] = sum(r["G"]["hash_ok"] for r in bp)
        out[g] = res
    out["kiem_tra"] = {"replay_lech": sum(not r.get("replay_khop", True) for r in rows), "roundtrip_lech": sum(bool(r["bp"]) and not r["bp"]["roundtrip_ok"] for r in rows),
                       "mau_loi_N": sum(bool(r.get("error")) for r in rows), "mau_loi_O": sum(bool(r.get("O_error")) for r in rows)}
    return out
