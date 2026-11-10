from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from lmgen.commands import add_config_arg, config_from_args, user_path

if TYPE_CHECKING:
    from lmgen.config import Config
    from lmgen.orchestrate.runner import RunCtx

RESCUE = "rescue"


class ContextError(RuntimeError):
    ...


def teacher_profiles(cfg: Config, kinds: Sequence[str]) -> list[str]:

    ladder = [x.provider for x in cfg.roles.solver_ladder if x.k > 0]
    out = [p for k in kinds if k in TEACHER_KINDS for p in ladder]
    out += [cfg.roles.solver_ladder[-1].provider] if RESCUE in kinds else []
    return list(dict.fromkeys(out))


def used_profiles(cfg: Config, kinds: Sequence[str]) -> list[str]:

    r = cfg.roles
    out = [r.writer.provider] if any(k in ("c2", "c3") for k in kinds) else []
    out += teacher_profiles(cfg, kinds) + [r.critic.provider]
    if r.audit.frac and any(k != "c5" for k in kinds):
        out.append(r.audit.provider)
    return list(dict.fromkeys(out))


def optional_profiles(cfg: Config, kinds: Sequence[str]) -> set[str]:

    return {cfg.roles.critic.provider} if set(kinds) == {"c5"} else set()


def hour_caps(cfg: Config) -> dict[str, Any]:

    from lmgen.ledger.db import HourCap

    return {name: HourCap(cfg.budget.kimi_modal_hours, p.timeout_s) for name, p in cfg.providers.items()
            if p.adapter == "kimi_modal"}


def load_denylist(cfg: Config) -> Any:

    from lmgen.paths import denylist_path
    from lmgen.world.denylist import DenyList

    path = denylist_path(cfg)
    if not path.is_file():
        return None
    try:
        loaded = DenyList.load(path)
    except ValueError as e:
        raise ContextError(str(e)) from None
    if len(loaded):
        n = len(loaded)
        raise ContextError(
            f"{path} is a non-empty deny-list ({n} {'hash' if n == 1 else 'hashes'}). "
            "Run `doctor --build-denylist` to replace it with an empty name set."
        )
    return loaded


def asr_channels(cfg: Config) -> dict[str, Any]:
    from lmgen.paths import REPO

    out: dict[str, Any] = {}
    if cfg.asr.oof_block_cache:
        from lmgen.asr.channels import CacheChannel
        p = Path(cfg.asr.oof_block_cache)
        out["cache"] = CacheChannel(p if p.is_absolute() else REPO / p)
    if cfg.asr.noise_model:
        from lmgen.asr.channels import NoiseChannel
        from lmgen.asr.noise_fit import NoiseModel
        p = Path(cfg.asr.noise_model)
        out["noise"] = NoiseChannel(NoiseModel.load(p if p.is_absolute() else REPO / p))
    return out


async def run_cases(ctx: RunCtx, kinds: list[str], *, pilot: int | None, max_usd: Decimal | None,
                    packets: Path | None, parallel: int) -> list[dict]:

    from lmgen.cases import make_source
    from lmgen.orchestrate.runner import run_case

    outs = []
    for kind in kinds:
        src = make_source(kind, ctx.cfg, packets=packets)
        ctx.ledger.plan(src.plan(ctx, pilot))
        outs.append(await run_case(ctx, src, pilot=pilot, max_usd=max_usd, parallel=parallel))
        if ctx.halt.is_set():
            break
    return outs
