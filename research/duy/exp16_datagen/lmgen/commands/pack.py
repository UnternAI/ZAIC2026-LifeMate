from __future__ import annotations

import argparse

from lmgen.commands import add_config_arg, config_from_args


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("pack", help="tar.gz + sha256 of a run; refuses on key-shaped strings")
    add_config_arg(p)
    p.add_argument("--run", "-r", required=True, help="run name or directory")


def run(args: argparse.Namespace) -> int:
    from lmgen.paths import resolve_run
    from lmgen.export.pack import PackError, pack

    rd = resolve_run(args.run, config_from_args(args))
    if not rd.root.is_dir():
        print(f"pack: no run directory {rd.root}")
        return 1
    try:
        path, digest = pack(rd)
    except PackError as e:
        print(f"pack: {e}")
        return 1
    print(f"{path}\nsha256 {digest}")
    return 0
