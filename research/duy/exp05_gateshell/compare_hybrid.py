from __future__ import annotations

import argparse
import json

from compare_ab import compare, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("arm")
    ap.add_argument("--subset-base", help="base rerun on the arm's ids (noise check on the subset)")
    ap.add_argument("--json")
    a = ap.parse_args()
    base, _ = load(a.base)
    arm, _ = load(a.arm)
    missing = sorted(set(arm) - set(base))
    assert not missing, f"arm ids not in base: {missing[:5]}"
    hybrid = {i: arm.get(i, r) for i, r in base.items()}
    out = {"hybrid_vs_base": compare(base, hybrid), "n_subset": len(arm)}
    if a.subset_base:
        sb, _ = load(a.subset_base)
        assert set(sb) == set(arm), "subset base must cover exactly the arm's ids"
        out["arm_vs_subset_base"] = compare(sb, arm)
        out["subset_base_vs_base"] = compare({i: base[i] for i in sb}, sb)
    for k in ("hybrid_vs_base", "arm_vs_subset_base", "subset_base_vs_base"):
        if k in out:
            c = out[k]
            print(f"{k:22s} n={c['n']} {c['base']['score']:.2f} -> {c['arm']['score']:.2f} delta {c['delta']:+.2f} "
                  f"CI {c['ci95']} act {c['act_delta']:+.2f} ask {c['arm']['ask'] - c['base']['ask']:+.2f} "
                  f"better/worse {c['changed']['better']}/{c['changed']['worse']}")
    if a.json:
        json.dump(out, open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
