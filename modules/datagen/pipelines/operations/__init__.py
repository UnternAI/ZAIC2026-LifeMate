from __future__ import annotations
import argparse
from modules.datagen.runtime.configuration import Config, load_config


def config_from_args(args: argparse.Namespace) -> Config:
    return load_config(*(args.config or ()))
