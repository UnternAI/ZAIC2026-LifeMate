from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess

from modules.datagen.contracts.episodes.work import ASK_TOOL
from modules.datagen.sources.curriculum.splits import gold_apps

from common.env import REPO_ROOT

ROOT = REPO_ROOT


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def id_digest(values):
    return hashlib.sha256(("\n".join(sorted(values)) + "\n").encode()).hexdigest()


def format_surfaces(schema, arguments):
    dates, fuzzy, undeclared = [], 0, 0
    if not isinstance(schema, dict) or not isinstance(arguments, dict):
        return dates, fuzzy, undeclared
    for name, value in arguments.items():
        field = schema.get("properties", {}).get(name)
        if field is None:
            undeclared += 1
            continue
        if field.get("format") in {"date", "date-time", "time"} and isinstance(
            value, str
        ):
            dates.append(field["format"])
        fuzzy += int(field.get("x-match") == "fuzzy" and isinstance(value, str))
        nested_dates, nested_fuzzy, nested_undeclared = format_surfaces(field, value)
        dates.extend(nested_dates)
        fuzzy += nested_fuzzy
        undeclared += nested_undeclared
    return dates, fuzzy, undeclared


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    arguments = parser.parse_args(argv)
    run(arguments.data_root.resolve(), arguments.out)
    return 0
