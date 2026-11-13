from __future__ import annotations

import argparse

from modules.datagen.pipelines.operations import config_from_args
from modules.datagen.runtime.paths import resolve_run


def run(args: argparse.Namespace) -> int:
    from modules.datagen.sources.curriculum.splits import build_splits
    from modules.datagen.evaluation.native_report.batch import build_report
    from modules.datagen.evaluation.native_report.html import render_html

    cfg = config_from_args(args)
    rd = resolve_run(args.run, cfg)
    if not rd.ledger.exists():
        print(f"report: no ledger at {rd.ledger}")
        return 1
    target = args.out
    admit = getattr(args, "admit", "ledger")
    report = build_report(
        rd, cfg, build_splits(cfg), output_dir=target, admit=admit
    )
    if args.html:
        render_html(report, target / "report.html")
    t = report["ledger"]["total"]
    print(
        f"run {report['run']}: planned {t['planned']} accepted {t['accepted']} "
        f"balanced={report['ledger']['balanced']} release_ready={report['release_ready']}"
        + (f" admission={admit}" if admit != "ledger" else "")
    )
    for g in report["batch_gates"]:
        print(f"  {g['status']:7s} {g['name']}  {', '.join(g['reason_codes'])}")
    print(
        f"wrote {target / 'report.json'}"
        + (f" and {target / 'report.html'}" if args.html else "")
    )
    return 0
