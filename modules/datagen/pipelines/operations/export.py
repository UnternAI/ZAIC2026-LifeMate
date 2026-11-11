from __future__ import annotations

import argparse
import json

from modules.datagen.pipelines.operations import config_from_args


def run(args: argparse.Namespace) -> int:
    from modules.datagen.sft.episodes import ExportError
    from modules.datagen.sft.episodes import load_tok
    from modules.datagen.sft.episodes.sessions import export_sessions
    from modules.datagen.sft.episodes.sft import export_dpo
    from modules.datagen.sft.episodes.sft import export_sft
    from modules.datagen.runtime.paths import resolve_run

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
                print(
                    "export: this run has no DPO pairs of accepted slots (C4 writes them)"
                )
                return 1
    except ExportError as e:
        print(f"export: {e}")
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    print(f"wrote {out}")
    return 0
