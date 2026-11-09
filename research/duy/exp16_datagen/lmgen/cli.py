from __future__ import annotations

import argparse
import importlib

from lmgen.commands import COMMANDS
from lmgen.world import audit_hook


def main(argv: list[str] | None = None) -> int:
    audit_hook.install()
    args = build_parser().parse_args(argv)
    return int(args._module.run(args))
