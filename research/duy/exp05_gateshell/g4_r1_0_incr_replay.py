from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import gs_common

import gates_audit


MODULES = "gates,g2_read_paging_drop,g2_create_optdrop,g3_0_phone_digits,g4_r1_0_read_minimal"
FLAG = "--g4-r1-0-read-minimal"
HOOK = "g4_r1_0_read_minimal"


def digits_to_words(s: str) -> str:
    return re.sub(r"\b\d{1,3}\b", lambda m: num_words(int(m.group())), s)


def words_to_digits(s: str) -> str:
    return re.sub(r"\b(" + "|".join(map(re.escape, _W2D)) + r")\b", lambda m: _W2D[m.group()], s)


def degrade_fn(mode: str):
    steps = {"none": [], "nodiac": [strip_diacritics], "words": [digits_to_words], "digits": [words_to_digits],
             "nodiac_words": [digits_to_words, strip_diacritics],
             "nodiac_digits": [words_to_digits, strip_diacritics]}[mode]

    def f(text):
        for st in steps:
            text = st(text)
        return text
    return f


def patch_samples(mode: str):

    if mode == "none":
        return
    import common.env as ce
    orig, f = ce.load_samples, degrade_fn(mode)

    def load(*a, **kw):
        out = []
        for s in orig(*a, **kw):
            s = dict(s)
            if isinstance(s.get("audio_text"), str):
                s["audio_text"] = f(s["audio_text"])
            hist = []
            for t in s.get("history") or []:
                t = dict(t)
                if t.get("role") == "user" and isinstance(t.get("audio_text"), str):
                    t["audio_text"] = f(t["audio_text"])
                hist.append(t)
            s["history"] = hist
            out.append(s)
        return out
    ce.load_samples = load


def one_file(path: str, frozen: list[str], flag: list[str], modules: str, hook: str) -> dict:
    rows = [json.loads(l) for l in open(path)]
    base = gates_audit.dev_replay(frozen, rows, modules)
    arm = gates_audit.dev_replay(frozen + flag, rows, modules)
    d = {i: arm["scores"][i] - base["scores"][i] for i in base["scores"]}
    own = [x for x in arm["detail"] if x["hook"] == hook]
    by_id = {r["id"]: r for r in rows}
    for x in own:
        x["gold"] = [c for c in by_id[x["id"]]["gold"] if c["name"] == x["name"]]
        x["delta"] = round(d[x["id"]], 4)
    return {"file": Path(path).name, "n": len(rows),
            "base": round(100 * sum(base["scores"].values()) / len(rows), 3),
            "delta": round(100 * sum(d.values()) / len(rows), 3),
            "sum_delta": sum(d.values()),
            "better": [i for i, x in d.items() if x > 1e-6], "worse": [i for i, x in d.items() if x < -1e-6],
            "fires": {k: v for k, v in arm["fires"].items() if k.startswith(hook)},
            "base_fires_own": {k: v for k, v in base["fires"].items() if k.startswith(hook)},
            "detail": own}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--frozen", default=FROZEN)
    ap.add_argument("--flag", default=FLAG)
    ap.add_argument("--modules", default=MODULES)
    ap.add_argument("--hook", default=HOOK)
    ap.add_argument("--degrade", default="none", choices=["none", "nodiac", "words", "digits", "nodiac_words",
                                                         "nodiac_digits"])
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    patch_samples(a.degrade)
    frozen, flag = a.frozen.split(), a.flag.split()
    results = [one_file(p, frozen, flag, a.modules, a.hook) for p in a.rows]
    tot = Counter()
    for r in results:
        print(f"{r['file']:44s} n={r['n']:3d} base {r['base']:6.2f}  incremental {r['delta']:+.3f}  "
              f"better {len(r['better'])} worse {len(r['worse'])}  fires {r['fires']}")
        if (a.show or r["worse"]) and not a.aggregate_only:
            for x in r["detail"]:
                print("     ", x["id"], x["effect"], f"delta {x['delta']:+.3f}", x["name"], x["before"], "->", x["after"],
                      "| gold", [c.get("arguments") for c in x["gold"]], "|", x["text"][:100])
        tot["n"] += r["n"]
        tot["better"] += len(r["better"])
        tot["worse"] += len(r["worse"])
        tot["sum_delta"] += r["sum_delta"]
        for k, v in r["fires"].items():
            tot[k] += v
        tot["fire_samples"] += len({x["id"] for x in r["detail"]})
    print(f"TOTAL degrade={a.degrade} files={len(results)} n={tot['n']} incremental_mean_per_file "
          f"{sum(r['delta'] for r in results) / len(results):+.3f} incremental_sum_over_files "
          f"{sum(r['delta'] for r in results):+.3f} better {tot['better']} worse {tot['worse']} "
          f"fire_samples {tot['fire_samples']} fires { {k: v for k, v in tot.items() if k.startswith(a.hook)} }")
    if a.out:
        slim = [{k: v for k, v in r.items() if not (a.aggregate_only and k in ("better", "worse", "detail"))}
                for r in results]
        Path(a.out).write_text(json.dumps(slim, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
