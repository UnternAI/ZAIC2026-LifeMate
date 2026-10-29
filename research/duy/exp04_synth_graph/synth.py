from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import datetime as dt
import fcntl
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from common.env import data_root, load_catalog, load_samples, zaic_tools
from common.scoring import call_match, score_sample
import vi_pools

ZT = zaic_tools("train")
from zaic_tools.executor import Simulator
from zaic_tools.utils import canon, state_hash, LIVE_APPS


POOLS = Path(os.environ.get("SYNTH_POOLS", OUT / "pools"))
SYNTH_APPS = OUT / "apps"
SOLVE_ROOT = Path(os.environ.get("SYNTH_SOLVE_ROOT", Path.home() / "lifemate_synth_solve"))
SOLVER_MODEL = os.environ.get("SYNTH_SOLVER_MODEL", "sonnet")
SOLVER2_MODEL = os.environ.get("SYNTH_SOLVER2_MODEL", "opus")
SOLVE_TIMEOUT = int(os.environ.get("SYNTH_SOLVE_TIMEOUT", "600"))
RENAME_RATE = float(os.environ.get("SYNTH_RENAME_RATE", "0.2"))
TRACKB_RATE = float(os.environ.get("SYNTH_TRACKB_RATE", "0.3"))
SWAP_RATE = float(os.environ.get("SYNTH_SWAP_RATE", "0.6"))
ASK = "sys.ask_missing_info"
TZ = dt.timezone(dt.timedelta(hours=7))

CAT = load_catalog("train")
TRAIN_APPS = set(APPS_CAT)
HOLD = set((REPO / "configs" / "holdout_0.txt").read_text().split()) if (REPO / "configs" / "holdout_0.txt").exists() else \
    set(Path("configs/holdout_0.txt").read_text().split())


if SYNTH_APPS.exists():
    for _d in sorted(p for p in SYNTH_APPS.iterdir() if p.is_dir()):
        try:
            load_synth_app(_d)
        except Exception as _e:
            print(f"[synth] skip track-B app {_d.name}: {_e}", file=sys.stderr)


def rename_maps(bp):

    fwd_tool, back_tool, fwd_param, back_param, fwd_app = {}, {}, {}, {}, {}
    for app, al in (bp.get("rename") or {}).items():
        fwd_app[app] = al["app"]
        for t in APPS_CAT[app]["tools"]:
            m = t["name"].split(".", 1)[1]
            new = f'{al["app"]}.{al.get("tools", {}).get(m, m)}'
            fwd_tool[t["name"]], back_tool[new] = new, t["name"]
            pm = al.get("params", {}).get(m, {})
            fwd_param[t["name"]] = pm
            back_param[new] = {v: k for k, v in pm.items()}
    return {"tool": fwd_tool, "back": back_tool, "param": fwd_param, "pback": back_param, "app": fwd_app}


def spec_shown(t, R):

    s = {k: copy.deepcopy(t[k]) for k in ("name", "kind", "description", "parameters")}
    if t["name"] not in R["tool"]:
        return s
    pm = R["param"].get(t["name"], {})
    s["name"] = R["tool"][t["name"]]
    params = s["parameters"]
    params["properties"] = {pm.get(k, k): v for k, v in params.get("properties", {}).items()}
    if "required" in params:
        params["required"] = [pm.get(k, k) for k in params["required"]]
    if "x-one-of" in params:
        params["x-one-of"] = [[pm.get(k, k) for k in (g if isinstance(g, list) else [g])] for g in params["x-one-of"]]
    for o, n in pm.items():
        s["description"] = re.sub(rf"\b{re.escape(o)}\b", n, s.get("description") or "")
        for v in params["properties"].values():
            if v.get("description"):
                v["description"] = re.sub(rf"\b{re.escape(o)}\b", n, v["description"])
    blob = jdump(s)
    for o, n in sorted(R["tool"].items(), key=lambda z: -len(z[0])):
        blob = blob.replace(o, n)
    for o, n in R["app"].items():
        blob = re.sub(rf'"x-ref": "{o}\.', f'"x-ref": "{n}.', blob)
    return json.loads(blob)


def shown_catalog(bp):
    R = rename_maps(bp)
    return {spec_shown(t, R)["name"]: spec_shown(t, R) for app in bp["installed_apps"] for t in APPS_CAT[app]["tools"]} | \
        {ASK: {k: CAT[ASK][k] for k in ("name", "kind", "description", "parameters")}}


def kind(name):
    return "A" if name == ASK else {"read": "R", "write": "W"}.get(CAT.get(name, {}).get("kind"), "?")


def app_of(name):
    return name.split(".", 1)[0]


def jdump(o, **kw):
    return json.dumps(o, ensure_ascii=False, **kw)


def locked_append(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        for r in rows:
            f.write(jdump(r) + "\n")
        fcntl.flock(f, fcntl.LOCK_UN)


def read_jsonl(path: Path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if path.exists() else []


def train_ref():
    return [x for x in load_samples("train") if x["id"] not in HOLD]


def ep_dir(eid):
    return OUT / "episodes" / eid


def instantiate(app, now, people, rng, variant=None):
    pool = load_pool(app)
    if not pool:
        return {}
    vs = pool["variants"]
    v = copy.deepcopy(vs[variant if variant is not None else rng.randrange(len(vs))])
    st = vi_pools.fill(v, now, people, rng)

    blob = jdump(st)
    for coll, items in st.items():
        if isinstance(items, list) and len(items) > 4 and all(isinstance(i, dict) and "id" in i for i in items):
            keep = [i for i in items if blob.count(f'"{i["id"]}"') > 1 or rng.random() < 0.8]
            if len(keep) >= 3:
                st[coll] = keep
    return st


def sim_for(sample_ctx, states, current_time):
    inst = {app: {"tools": [t["name"] for t in APPS_CAT[app]["tools"]], "state": copy.deepcopy(states.get(app, {}))}
            for app in sample_ctx}
    return Simulator({"id": "x", "context": {"current_time": current_time, "installed_apps": inst}}, {"apps": list(APPS_CAT.values())})


def cmd_lint_pool(a):
    errs, warns, nv = lint_pool(a.app)
    for e in errs[:30]:
        print("ERROR", e)
    for w in warns[:30]:
        print("WARN", w)
    print(f"{a.app}: {nv} variants, {len(errs)} errors, {len(warns)} warnings")
    sys.exit(1 if errs else 0)


def cmd_lint_app(a):

    d = SYNTH_APPS / a.app
    errs = []
    try:
        entry = load_synth_app(d, require_ok=False)
    except Exception as e:
        print(f"ERROR import/catalog: {type(e).__name__}: {e}")
        sys.exit(1)
    from zaic_tools.apps import APPS, TOOLS
    if entry["id"] != a.app or a.app in TRAIN_APPS:
        errs.append("catalog id must equal the folder name and must not be a train app")
    if a.app not in APPS:
        errs.append(f"no App subclass with name = {a.app!r} in app.py")
    for k in ("name_vi", "description", "tools"):
        if not entry.get(k):
            errs.append(f"catalog entry needs {k}")
    for t in entry.get("tools", []):
        n = t.get("name", "")
        if not n.startswith(a.app + "."):
            errs.append(f"tool {n} must be named {a.app}.<method>")
        if TOOLS.get(n) != t.get("kind"):
            errs.append(f"tool {n}: catalog kind {t.get('kind')} but method kind {TOOLS.get(n)} (missing method or decorator)")
        prm = t.get("parameters", {})
        if prm.get("type") != "object" or not isinstance(prm.get("properties"), dict):
            errs.append(f"tool {n}: parameters must be a JSON schema object with properties")
            continue
        if set(prm.get("required", [])) - set(prm["properties"]):
            errs.append(f"tool {n}: required not in properties")
        for pn, ps in prm["properties"].items():
            if ps.get("type") not in ("string", "integer", "number", "boolean", "array"):
                errs.append(f"tool {n}.{pn}: bad type {ps.get('type')}")
            xr = ps.get("x-ref")
            if xr and (app_of(xr) not in APPS_CAT and app_of(xr) != a.app):
                errs.append(f"tool {n}.{pn}: x-ref {xr} points to an unknown app")
        if not t.get("description"):
            errs.append(f"tool {n}: description (Vietnamese) required")
    pe, pw, nv = lint_pool(a.app)
    errs += pe
    smoke = json.load(open(d / "smoke.json", encoding="utf-8")) if (d / "smoke.json").exists() else []
    if len(smoke) < len([t for t in entry.get("tools", []) if t.get("kind") == "write"]):
        errs.append("smoke.json must have at least one call per write tool")
    if not errs:
        rng = random.Random(0)
        now = dt.datetime(2026, 11, 10, 9, 0, tzinfo=TZ)
        apps = [a.app] + [x for x in ("contacts",) if any(app_of(t["parameters"]["properties"][p].get("x-ref", "")) == x for t in entry["tools"] for p in t["parameters"]["properties"])]
        people = vi_pools.People(rng)
        st = {x: instantiate(x, now, people, rng, variant=0 if x == a.app else None) for x in apps}
        sim = sim_for(apps, st, now.isoformat())
        for c in smoke:
            r = sim.call(c["name"], c.get("arguments") or {})
            ok = r.get("ok") and (c.get("expect", "done") != "done" or r.get("done") is not False)
            if not ok or re.match(r"^[A-Z]\w*(Error|Exception)\b", str(r.get("message", ""))):
                errs.append(f"smoke {c['name']}({jdump(c.get('arguments'))}) -> {jdump(r)[:200]}")
    for e in errs[:40]:
        print("ERROR", e)
    for w in pw[:20]:
        print("WARN", w)
    if errs:
        (d / "OK").unlink(missing_ok=True)
        print(f"{a.app}: {len(errs)} errors")
        sys.exit(1)
    (d / "OK").write_text("ok")
    print(f"{a.app}: OK ({nv} pool variants, {len(entry['tools'])} tools)")


def _flat(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from _flat(v)
    elif isinstance(o, list):
        for v in o:
            yield from _flat(v)
    else:
        yield o


def load_skeletons():
    p = OUT / "cache" / "skeletons.json"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(jdump([skeleton(x) for x in train_ref()]))
    return json.load(open(p, encoding="utf-8"))


def cmd_skeletons(a):
    sk = load_skeletons()
    print(len(sk), "skeletons;", Counter(s["behaviour"] for s in sk))


def app_profile(app):
    tools = APPS_CAT[app]["tools"]
    refs = set()
    for t in tools:
        for p in t["parameters"].get("properties", {}).values():
            r = p.get("x-ref")
            if r and app_of(r) != app:
                refs.add(app_of(r))
    return {"R": sum(t["kind"] == "read" for t in tools), "W": sum(t["kind"] == "write" for t in tools), "refs": refs}


PROFILES = {a: app_profile(a) for a in APPS_CAT if a != "sys"}


def swap_apps(sk, rng, usage):

    used = [s for s in sk["apps"] if s in PROFILES]
    need = {}
    for s in used:
        roles = Counter(c["role"] for c in sk["calls"] if c["app"] is not None and sk["apps"][c["app"]] == s)
        need[s] = roles
    referenced = {r for s in used for r in PROFILES[s]["refs"] if r in used}
    mapping, taken = {}, set()
    for s in used:
        if s in referenced or rng.random() >= SWAP_RATE:
            mapping[s] = s
            taken.add(s)
    for s in used:
        if s in mapping:
            continue
        refs_needed = {r for r in PROFILES[s]["refs"] if r in used}
        cands = [a for a, p in PROFILES.items()
                 if a not in taken and a not in used
                 and (p["R"] > 0) >= (need[s]["R"] > 0) and (p["W"] > 0) >= (need[s]["W"] > 0)
                 and (p["W"] == 0) == (PROFILES[s]["W"] == 0)
                 and refs_needed <= p["refs"] and load_pool(a)]
        synth_c = [c for c in cands if c not in TRAIN_APPS]
        if synth_c and rng.random() < TRACKB_RATE:
            cands = synth_c
        elif len(synth_c) < len(cands):
            cands = [c for c in cands if c in TRAIN_APPS]
        if not cands:
            mapping[s] = s
        else:
            w = [1.0 / (1 + usage.get(c, 0)) for c in cands]
            mapping[s] = rng.choices(cands, weights=w)[0]
        taken.add(mapping[s])
    return mapping


def _counter_next(n):
    p = OUT / "counter"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        cur = int(f.read().strip() or 0)
        f.seek(0)
        f.truncate()
        f.write(str(cur + n))
        fcntl.flock(f, fcntl.LOCK_UN)
    return cur


def install_freq():
    p = OUT / "cache" / "install_freq.json"
    if not p.exists():
        c = Counter(a for x in train_ref() for a in x["context"]["installed_apps"])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(jdump(dict(c)))
    return json.load(open(p))


TRAIN_BY_ID = None


def train_by_id():
    global TRAIN_BY_ID
    if TRAIN_BY_ID is None:
        TRAIN_BY_ID = {x["id"]: x for x in train_ref()}
    return TRAIN_BY_ID


def tool_specs(apps):
    out = []
    for app in apps:
        for t in APPS_CAT[app]["tools"]:
            out.append({k: t[k] for k in ("name", "kind", "description", "parameters")})
    out.append({k: CAT[ASK][k] for k in ("name", "kind", "description", "parameters")})
    return out


ID_RE = re.compile(r"\b[a-z]{1,8}_\d{2,}\b")


def required_ok(name, params):
    spec = CAT.get(name, {}).get("parameters", {})
    allowed = set(spec.get("required", []))
    for grp in spec.get("x-one-of", []) or []:
        allowed |= set(grp if isinstance(grp, list) else [grp])
    return set(params) <= allowed | set(spec.get("properties", {}))


def _shingles(text):
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i:i + 3]) for i in range(max(1, len(w) - 2))}


def _jacc(a, b):
    return len(a & b) / max(1, len(a | b))


_TRAIN_SH = None


def solver_prompt(rec, tool_path):
    import solver_prompt as prep
    bp = json.load(open(ep_dir(rec["id"]) / "blueprint.json"))
    tools = list(shown_catalog(bp).values())
    hist = []
    for t in rec["history"]:
        if t["role"] == "user":
            hist.append({"user": t["audio_text"]})
        else:
            hist.append({"assistant": t["text"], "tool_calls": t["tool_calls"], "tool_results": t["tool_results"]})
    ctx = {k: rec["context"][k] for k in ("current_time", "timezone", "location", "user_profile")}
    return prep.PROMPT.format(ask=ASK, tool=tool_path, rules=prep.RULES["v2"], fewshot="", ctx=jdump(ctx),
                              tools=jdump(tools), hist=jdump(hist), request=rec["audio_text"])


def cmd_solve(a):
    if (OUT / "QUOTA_EXHAUSTED").exists():
        print("QUOTA_EXHAUSTED:", (OUT / "QUOTA_EXHAUSTED").read_text()[:300])
        sys.exit(3)
    ids = [i for i in a.ids if json.load(open(ep_dir(i) / "exec.json")).get("ok")] if a.ids else []
    with cf.ThreadPoolExecutor(a.jobs) as pool:
        for eid, r in pool.map(lambda i: solve_one(i, a.second), ids):
            if "error" in r:
                print(eid, "ERROR", r["error"], r.get("message", ""))
            else:
                print(eid, f"score {r['score']:.2f}", "hash ok" if r["hash_match"] else "hash DIFF",
                      ("extra=" + jdump(r["extra"])) if r["extra"] else "", ("missing=" + jdump(r["missing"])) if r["missing"] else "")
    if (OUT / "QUOTA_EXHAUSTED").exists():
        print("QUOTA_EXHAUSTED")
        sys.exit(3)


def cmd_domain(a):
    doms = json.load(open(OUT / "domains.json", encoding="utf-8"))
    print(jdump(next(d for d in doms if d["app"] == a.app)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("observe")
    p = sub.add_parser("lint-pool"); p.add_argument("app")
    p = sub.add_parser("lint-app"); p.add_argument("app")
    sub.add_parser("skeletons")
    p = sub.add_parser("new-batch"); p.add_argument("--n", type=int, default=10); p.add_argument("--seed", type=int)
    p = sub.add_parser("show"); p.add_argument("id")
    p = sub.add_parser("exec"); p.add_argument("id")
    p = sub.add_parser("solve"); p.add_argument("ids", nargs="*"); p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--second", action="store_true", help=f"independent second solver ({SOLVER2_MODEL}) -> solve2.json")
    p = sub.add_parser("review-view"); p.add_argument("ids", nargs="+")
    p = sub.add_parser("verdict"); p.add_argument("id"); p.add_argument("verdict", choices=["accept", "reject"])
    p.add_argument("--reason", required=True); p.add_argument("--hard", action="store_true")
    p = sub.add_parser("stats"); p.add_argument("--recent", type=int, default=0)
    sub.add_parser("dist")
    sub.add_parser("status")
    p = sub.add_parser("domain"); p.add_argument("app")
    p = sub.add_parser("tool"); p.add_argument("dir"); p.add_argument("op", choices=["call", "batch", "validate", "final"])
    p.add_argument("payload", nargs="+"); p.add_argument("--why", default="")
    a = ap.parse_args()
    {"observe": cmd_observe, "lint-pool": cmd_lint_pool, "lint-app": cmd_lint_app, "skeletons": cmd_skeletons, "new-batch": cmd_new_batch,
     "show": cmd_show, "exec": cmd_exec, "solve": cmd_solve, "review-view": cmd_review_view, "verdict": cmd_verdict,
     "stats": cmd_stats, "dist": cmd_dist, "status": cmd_status, "domain": cmd_domain, "tool": cmd_tool}[a.cmd](a)


if __name__ == "__main__":
    main()
