from __future__ import annotations

import argparse

from modules.datagen.pipelines.operations import config_from_args


def run(args: argparse.Namespace) -> int:
    from modules.datagen.runtime.paths import resolve_run
    from modules.datagen.sft.episodes.pack import PackError
    from modules.datagen.sft.episodes.pack import pack

    rd = resolve_run(args.run, config_from_args(args))
    if not rd.root.is_dir():
        print(f"pack: no run directory {rd.root}")
        return 1
    try:
        path, digest = pack(rd, output_dir=args.out)
    except PackError as e:
        print(f"pack: {e}")
        return 1
    print(f"{path}\nsha256 {digest}")
    return 0
