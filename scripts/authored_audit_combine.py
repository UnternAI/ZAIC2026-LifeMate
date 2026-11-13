from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from authored_audit_qualify import Evidence, frozen_source_binding, require, sha256


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", required=True, dest="set_name")
    parser.add_argument("--qualification", action="append", required=True, type=Path)
    parser.add_argument("--universe", required=True, type=Path)
    parser.add_argument("--policy-exclusions", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--handoff", required=True, type=Path)
    args = parser.parse_args()
    delivery = deliver(combine(args.set_name, args.qualification, args.universe, args.policy_exclusions), args.out, args.handoff)
    print(json.dumps({k: delivery[k] for k in ("set", "counts", "accepted_cases", "effective_excluded_cases", "completed_binding", "manifest")}))


if __name__ == "__main__":
    main()
