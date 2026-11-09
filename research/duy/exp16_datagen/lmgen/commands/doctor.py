from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Callable

from lmgen.commands import add_config_arg, config_from_args, user_path
from lmgen.config import Config
from lmgen.paths import REPO, denylist_path

Result = tuple[str, str]


def _zaic_tools(cfg: Config) -> Result:
    from common.env import zaic_tools

    zt = zaic_tools("train")
    return "ok", f"train zaic_tools loaded from {Path(zt.__file__).parent.relative_to(REPO)}"


def _prices(cfg: Config) -> Result:
    bad = []
    for name in dict.fromkeys(cfg.resolve_alias(p) for p in (
            cfg.roles.writer.provider, cfg.roles.critic.provider, cfg.roles.audit.provider,
            *(r.provider for r in cfg.roles.solver_ladder))):
        prof = cfg.providers[name]
        if prof.adapter != "mock" and (prof.pricing is None or prof.pricing.output_per_m is None):
            bad.append(name)
    if bad:
        return "fail", f"output price missing for used profile(s) {bad}; set pricing.output_per_m"
    return "ok", "every used profile has an output price"


def _cards(cfg: Config) -> Result:

    from lmgen.cases.c2_synth import load_cards
    from lmgen.world.denylist import DenyList

    path = denylist_path(cfg)
    cards = load_cards()
    if not path.is_file():
        return "warn", f"{len(cards)} cards loaded but the deny-list is missing, so card ids were not checked"
    deny = DenyList.load(path)
    hits = [c.id for c in cards if deny.hit(c.id)]
    if hits:
        return "fail", f"{len(hits)} card id(s) equal a public-only name, remove them from configs/domains.yaml: {', '.join(hits)}"
    return "ok", f"{len(cards)} domain cards, none equal to a deny-list name"
