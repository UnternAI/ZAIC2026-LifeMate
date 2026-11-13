"""Versioned agent flags: explicit V9 values take precedence over V75 values."""
from __future__ import annotations

import os


def get_env(name: str, default: str | None = None) -> str | None:

    suffix = name.removeprefix("V9_").removeprefix("V75_")
    current = "V9_" + suffix
    if current in os.environ:
        return os.environ[current]
    return os.environ.get("V75_" + suffix, default)
