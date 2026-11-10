from __future__ import annotations

import argparse
import json

from lmgen.commands import add_config_arg, config_from_args, user_path


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("export", help="rows (train spec), C2 sessions or DPO pairs of a run")
    add_config_arg(p)
    p.add_argument("--run", "-r", required=True, help="run name or directory")
    p.add_argument("--format", required=True, choices=("sft", "sessions", "dpo"))
    p.add_argument("--out", type=user_path, help="output directory (default <run>/export)")
    p.add_argument("--sources", nargs="*", help="sft only: keep these row sources (c1_blind c2_synth ...)")


def run(args: argparse.Namespace) -> int:
    from lmgen.export import ExportError, load_tok
    from lmgen.export.sessions import export_sessions
    from lmgen.export.sft import export_dpo, export_sft
    from lmgen.paths import resolve_run

    cfg = config_from_args(args)
    rd = resolve_run(args.run, cfg)
    if not rd.ledger.exists():
        print(f"export: no ledger at {rd.ledger}")
        return 1
    out = args.out or rd.root / "export"
    try:
        if args.format == "sft":
            result = export_sft(rd, load_tok(cfg), sources=args.sources, out_dir=out)
        elif args.format == "sessions":
            result = export_sessions(rd, out_dir=out / "sessions")
        else:
            result = export_dpo(rd, out_dir=out)
            if not result["pairs"]:
                print("export: this run has no DPO pairs of accepted slots (C4 writes them)")
                return 1
    except ExportError as e:
        print(f"export: {e}")
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    print(f"wrote {out}")
    return 0
