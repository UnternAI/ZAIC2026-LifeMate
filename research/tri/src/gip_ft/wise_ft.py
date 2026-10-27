from __future__ import annotations

import argparse
from pathlib import Path

import torch


def state(path: Path) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck.get("model", ck) if isinstance(ck, dict) else ck


if __name__ == "__main__":
    main()
