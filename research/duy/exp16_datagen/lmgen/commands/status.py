from __future__ import annotations

import argparse

from lmgen.commands import add_config_arg, config_from_args
from lmgen.ledger.db import Ledger
from lmgen.paths import resolve_run


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("status", help="counts, spend and halts of a run")
    add_config_arg(p)
    p.add_argument("--run", "-r", required=True, help="run name (outputs/duy_exp16_<name>) or a run directory path")
    p.add_argument("--json", action="store_true", help="print machine-readable JSON")


def run(args: argparse.Namespace) -> int:
    import json

    from lmgen.commands.run import hour_caps

    cfg = config_from_args(args)
    path = resolve_run(args.run, cfg).ledger
    try:
        led = Ledger(path, None, create=False)
    except FileNotFoundError:
        print(f"status: no ledger at {path}")
        return 1
    with led:
        counts, spend, halts = led.counts(), led.spend(), led.halts()
        digest = led.recipe_digest
        hours = {p: {"busy": round(led.busy_hours(p, timeout_s=c.timeout_s), 3), "cap": c.hours}
                 for p, c in hour_caps(cfg).items()}
    if args.json:
        print(json.dumps({"recipe": digest, "counts": counts, "spend": spend, "gpu_hours": hours, "halts": halts},
                         default=str, ensure_ascii=False, indent=2))
        return 0
    print(f"run {path.parent.name}  recipe {digest[:12]}")
    t = counts["total"]
    print(f"slots: planned {t['planned']} = accepted {t['accepted']} + rejected {t['rejected_fail']} fail / "
          f"{t['rejected_unknown']} unknown + blocked_infra {t['blocked_infra']} + unsent {t['unsent']} + open {t['open']}")
    for case, c in sorted(counts["cases"].items()):
        print(f"  {case}: planned {c['planned']} accepted {c['accepted']} rejected {c['rejected_fail']}/{c['rejected_unknown']} "
              f"blocked {c['blocked_infra']} unsent {c['unsent']} open {c['open']}  stages {c['by_stage']}")
    print(f"dispatches: {counts['dispatches'] or 'none'}")
    print(f"spend USD: settled {spend['settled']:.4f}  in flight {spend['reserved_open']:.4f}  "
          f"retained (uncertain) {spend['retained_uncertain']:.4f}")
    for case, s in sorted(spend["by_case"].items()):
        print(f"  {case}: settled {s['settled']:.4f} in flight {s['reserved_open']:.4f} retained {s['retained_uncertain']:.4f}")
    for p, h in hours.items():
        print(f"GPU hours {p}: busy {h['busy']:.2f} of cap {h['cap']}")
    print("halts: " + ("none" if not halts else ""))
    for h in halts:
        print(f"  {h['created']}  {h['reason']}")
    return 0
