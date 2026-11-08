from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PTS = 100.0
MDE_K = 2.8
Z_MIN = 1.96
GOLD_MAX_PCT = 0.5
R_ROUNDS = 2
DROP_MAX = 0.025 * PTS
SEED = 0
N_SIM = 2000


def _main_repo() -> Path:
    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                             capture_output=True, text=True, check=True).stdout.strip()
        return Path(out).parent
    except Exception:
        return REPO


MAIN = _main_repo()


def holdout_ids() -> set[str]:
    for root in (REPO, MAIN):
        p = root / "configs" / "holdout_0.txt"
        if p.exists():
            return set(p.read_text().split())
    raise FileNotFoundError("configs/holdout_0.txt")


_CACHE: dict[str, dict] = {}


def rows(tag: str) -> dict[str, dict]:
    if tag not in _CACHE:
        _CACHE[tag] = load_rows(tag)
        bad = holdout_ids() & set(_CACHE[tag])
        assert not bad, f"{tag}: {len(bad)} holdout_0 ids; the H5 replay uses dev ids only"
    return _CACHE[tag]


def pooled(tags: list[str], ids: list[str]) -> dict[str, dict]:

    rs = [rows(t) for t in tags]
    return {i: {"score": sum(r[i]["score"] for r in rs) / len(rs), "behaviour": rs[0][i]["behaviour"],
                "unseen": rs[0][i]["unseen"], "fires": set().union(*[r[i]["fires"] for r in rs])} for i in ids}


def paired(d: list[float]) -> dict:

    n = len(d)
    m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    z = m / se if se > 0 else (math.inf if m > 0 else 0.0)
    return {"n": n, "delta": PTS * m, "sd": PTS * sd, "se": PTS * se, "z": z, "mde": MDE_K * PTS * se}


def mean_pts(xs: list[float]) -> float:
    return PTS * sum(xs) / len(xs) if xs else float("nan")


def split_halves(ids: list[str], beh: dict[str, str], seed: int, strat: bool = True) -> tuple[set, set]:

    rng = random.Random(seed)
    a, b = set(), set()
    groups: dict[str, list[str]] = {}
    for i in sorted(ids):
        groups.setdefault(beh[i] if strat else "all", []).append(i)
    for k in sorted(groups):
        g = groups[k]
        rng.shuffle(g)
        for j, i in enumerate(g):
            (a if j % 2 == 0 else b).add(i)
    return a, b


def clauses_h_z_m_u(d: list[float], half: list[int], unseen: list[bool], tol_se: bool = False) -> dict:

    st = paired(d)
    hv = [mean_pts([x for x, h in zip(d, half) if h == k]) for k in (0, 1)]
    du = [x for x, u in zip(d, unseen) if u]
    un = mean_pts(du) if du else 0.0
    ok_u = un >= 0 if not tol_se else (un >= -(paired(du)["se"] if len(du) > 1 else 0.0))
    return {"H": hv[0] >= 0 and hv[1] >= 0 and max(hv) > 0, "Z": st["z"] >= Z_MIN, "M": st["delta"] > st["mde"],
            "U": ok_u}


def sim_rates(d: list[float], half: list[int], unseen: list[bool], n_sim: int = N_SIM, seed: int = 0) -> dict:

    rng = random.Random(seed)
    n = len(d)
    idx = [[i for i in range(n) if half[i] == k] for k in (0, 1)]
    out = {"null": [0, 0], "boot": [0, 0]}
    for _ in range(n_sim):
        flip = [x if rng.random() < 0.5 else -x for x in d]
        for key, vec, hh, uu in (("null", flip, half, unseen),):
            for j, tol in enumerate((False, True)):
                out[key][j] += all(clauses_h_z_m_u(vec, hh, uu, tol).values())
        pick = [i for k in (0, 1) for i in (rng.choice(idx[k]) for _ in idx[k])]
        v = [d[i] for i in pick]
        hh = [half[i] for i in pick]
        uu = [unseen[i] for i in pick]
        for j, tol in enumerate((False, True)):
            out["boot"][j] += all(clauses_h_z_m_u(v, hh, uu, tol).values())
    return {"null_accept": out["null"][0] / n_sim, "null_accept_A1": out["null"][1] / n_sim,
            "boot_accept": out["boot"][0] / n_sim, "boot_accept_A1": out["boot"][1] / n_sim}


def _report(name: str) -> dict:
    p = OUT / name
    return json.load(open(p)) if p.exists() else {}


B0 = ["b0_a", "b0_b"]


def C(name, arm, parent, hooks, hand, pop="dev", mode="full", prior=(), rewrite_only=False, note=""):
    return dict(name=name, arm=arm, parent=parent, hooks=hooks, hand=hand, pop=pop, mode=mode, prior=list(prior),
                rewrite_only=rewrite_only, note=note)


def population_tag(pop: str) -> str:
    return "b0_a" if pop == "dev" else "conf_none"


def d_live(c: dict, ids: list[str], pool: bool) -> tuple[dict[str, float], dict[str, dict], set, list, list]:

    def with_extra(tags):
        return tags + [x for t in tags for x in EXTRA_RUNS.get(t, []) if rows_path(x).exists()]
    arm_tags = with_extra(c["arm"]) if pool else c["arm"][:1]
    par_tags = with_extra(c["parent"]) if pool else c["parent"][:1]
    arm_ids = sorted(set.intersection(*[set(rows(t)) for t in arm_tags + par_tags]))
    arm = pooled(arm_tags, arm_ids)
    par = pooled(par_tags, arm_ids)
    d = {i: 0.0 for i in ids}
    for i in arm_ids:
        d[i] = arm[i]["score"] - par[i]["score"]
    base = rows(population_tag(c["pop"]))
    meta = {i: (arm[i] if i in arm else base[i]) for i in ids}
    return d, meta, set(arm_ids), arm_tags, par_tags


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and (math.isnan(x))):
        return "-"
    return f"{x:+.{nd}f}"


if __name__ == "__main__":
    main()
