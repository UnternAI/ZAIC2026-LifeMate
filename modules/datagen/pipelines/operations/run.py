from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import datetime
from datetime import timezone
from decimal import Decimal
from pathlib import Path
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import Any

from modules.datagen.pipelines.operations import config_from_args

if TYPE_CHECKING:
    from modules.datagen.runtime.configuration import Config
    from modules.datagen.pipelines.native.runner import RunCtx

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

    from modules.datagen.runtime.storage.episode_store.db import HourCap

    return {
        name: HourCap(cfg.budget.kimi_modal_hours, p.timeout_s)
        for name, p in cfg.providers.items()
        if p.adapter == "kimi_modal"
    }


def load_denylist(cfg: Config) -> Any:
    from modules.datagen.runtime.paths import denylist_path
    from modules.datagen.world.denylist import DenyList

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
    from modules.datagen.runtime.paths import REPO

    out: dict[str, Any] = {}
    if cfg.asr.oof_block_cache:
        from modules.datagen.sources.asr.channels import CacheChannel

        p = Path(cfg.asr.oof_block_cache)
        out["cache"] = CacheChannel(p if p.is_absolute() else REPO / p)
    if cfg.asr.noise_model:
        from modules.datagen.sources.asr.channels import noise_channel

        p = Path(cfg.asr.noise_model)
        if cfg.asr.case_mix is None:
            out["noise"] = noise_channel(p if p.is_absolute() else REPO / p)
        else:
            from modules.datagen.sources.asr.case_mix import CaseMix

            out["noise"] = noise_channel(p if p.is_absolute() else REPO / p, CaseMix.from_cfg(cfg.asr.case_mix))
    return out


def plan_sources(
    ctx: RunCtx, kinds: list[str], *, pilot: int | None, packets: Path | None
):

    from modules.datagen.sources.synthetic import make_source

    sources = [make_source(kind, ctx.cfg, packets=packets) for kind in kinds]

    for src in sources:
        if hasattr(src, "configure"):
            src.configure(ctx)
        ctx.ledger.plan(src.plan(ctx, pilot))
    return sources
