from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from modules.datagen.agents import authored as stations
from modules.datagen.sources.authored.pack import AuthoredPack
from modules.datagen.sources.authored.pack import dump

REFERENCE_FLOWS = frozenset({"A1", "A2", "A4b"})


def pack_dir(root: Path, family: str, version: int) -> Path:
    return root / "packs" / family / f"v{version}"


def check_dir(root: Path, family: str) -> Path:
    return root / "check" / family


def _said(value: object, text: str) -> bool:
    return str(value).casefold() in text.casefold()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
