from __future__ import annotations

import argparse
import json
from collections import Counter
from types import SimpleNamespace

import gs_common

from common.env import load_catalog
from lifemate import CatalogTool, model_name

import gates
import g4_r3_0_read_minimal as g4


def tools_of(split: str) -> list:
    return [CatalogTool(name=model_name(s["name"]), spec=s, env=None) for s in load_catalog(split).values()]


if __name__ == "__main__":
    main()
