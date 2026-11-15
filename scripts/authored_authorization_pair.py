from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil

from modules.datagen.sources.authored.authorization_pair import AuthorizationPair, audit_pair


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("seed")
    for name in ("source", "source-report", "config", "destination"): s.add_argument(f"--{name}", type=Path, required=True)
    c = sub.add_parser("check")
    c.add_argument("--pack", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "seed":
        result = seed(args.source, args.source_report, args.config, args.destination)
        print(json.dumps({"pack": result["pack"], "b7_b32_byte_unchanged": result["b7_b32_byte_unchanged"], "release_ready": False}))
    else:
        result = check(args.pack, args.out)
        print(json.dumps(result))
        return 0 if result["checker_ok"] and result["proof"]["reference_status"] == "pass" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
