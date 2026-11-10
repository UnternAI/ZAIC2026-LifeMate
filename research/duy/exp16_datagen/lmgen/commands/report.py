from __future__ import annotations

import argparse

from lmgen.commands import add_config_arg, config_from_args
from lmgen.paths import resolve_run


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("report", help="C8 batch quality report of a run")
    add_config_arg(p)
    p.add_argument("--run", "-r", required=True, help="run name (outputs/duy_exp16_<name>) or a run directory path")
    p.add_argument("--html", action="store_true", help="also write report.html")


def run(args: argparse.Namespace) -> int:
    from lmgen.plan.splits import build_splits
    from lmgen.report.batch import build_report
    from lmgen.report.html import render_html

    cfg = config_from_args(args)
    rd = resolve_run(args.run, cfg)
    if not rd.ledger.exists():
        print(f"report: no ledger at {rd.ledger}")
        return 1
    report = build_report(rd, cfg, build_splits(cfg))
    if args.html:
        render_html(report, rd.report / "report.html")
    t = report["ledger"]["total"]
    print(f"run {report['run']}: planned {t['planned']} accepted {t['accepted']} "
          f"balanced={report['ledger']['balanced']} release_ready={report['release_ready']}")
    for g in report["batch_gates"]:
        print(f"  {g['status']:7s} {g['name']}  {', '.join(g['reason_codes'])}")
    print(f"wrote {rd.report / 'report.json'}" + (f" and {rd.report / 'report.html'}" if args.html else ""))
    return 0
