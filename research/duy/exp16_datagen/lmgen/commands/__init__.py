from __future__ import annotations

import argparse
from pathlib import Path

from lmgen.config import Config, load_config
from lmgen.paths import CONFIGS

COMMANDS = ("doctor", "status", "probe", "fit_noise", "parity", "plan", "run", "student_rollout", "rescue",
            "report", "release", "export", "pack")


def user_path(text: str) -> Path:

    return Path(text).expanduser()


def add_config_arg(parser: argparse.ArgumentParser) -> None:

    parser.add_argument("--config", "-c", action="append", type=user_path, default=[],
                        help="YAML config layer (repeatable); default configs/base.yaml")


def config_from_args(args: argparse.Namespace) -> Config:
    return load_config(*(args.config or [CONFIGS / "base.yaml"]))
