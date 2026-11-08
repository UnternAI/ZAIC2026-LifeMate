from __future__ import annotations

import argparse
import json
import random

SEEDS = (0, 1, 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="+", required=True)
    args = parser.parse_args()
    print(json.dumps(interleave(args.ids), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
