from __future__ import annotations

import argparse
import hashlib
import inspect
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def install_synth_modules(paths: list[Path]) -> None:

    import importlib.util
    from lifemate import synth_time_apps
    mods = []
    for p in paths:
        spec = importlib.util.spec_from_file_location(f"core_synth_{p.stem}", p.resolve())
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        mods.append(m)
    orig = synth_time_apps.register

    def register(zt):
        out = orig(zt)
        for m in mods:
            out = out + m.register(zt)
        return out

    synth_time_apps.register = register


if __name__ == "__main__":
    main()
