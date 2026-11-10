from __future__ import annotations

import argparse
import asyncio
import json
import os
from decimal import Decimal

from lmgen.commands import add_config_arg, config_from_args, user_path
from lmgen.config import RecipeIdentity
from lmgen.ledger.blobs import BlobStore
from lmgen.ledger.db import Ledger

from lmgen.providers.cache import ResponseCache
from lmgen.providers.probe import probe_dir, run_probe, save_report

PROBE_USD_CAP = Decimal("0.50")


async def _probe(provider, n: int):
    try:
        return await run_probe(provider, n)
    finally:
        await provider.aclose()
