from __future__ import annotations

import argparse
import json
from collections import Counter
from decimal import Decimal
from typing import Any

from lmgen.commands import add_config_arg, config_from_args, user_path
from lmgen.commands.run import CASES, ContextError, build_ctx

REQUEST_BYTES = 60_000


def worst_case_usd(cfg: Any, rows: list) -> Decimal:

    from lmgen.harness.adapter import render_spec
    from lmgen.harness.loop import MAX_RESAMPLES
    from lmgen.providers.base import Pricing
    from lmgen.providers.pricing import reserve_usd

    rounds = render_spec(cfg, "text", "infer").max_rounds * (MAX_RESAMPLES + 1)
    total = Decimal(0)
    for rung in cfg.roles.solver_ladder:
        p = cfg.resolve_profile(rung.provider).pricing
        if p.output_per_m is None:
            continue
        pricing = Pricing(p.input_miss_per_m, p.input_hit_per_m, p.output_per_m, p.peak_multiplier, p.peak_windows_utc)
        total += reserve_usd(pricing, REQUEST_BYTES, cfg.roles.solver_max_tokens) * rung.k * rounds
    return total * sum(len(r.tracks) for r in rows)
