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


def _denylist(cfg: Config, build: bool) -> Result:

    path = denylist_path(cfg)
    if build:
        from lmgen.world.denylist import DenyList

        path.parent.mkdir(parents=True, exist_ok=True)
        DenyList.from_names(()).save(path)
    if not path.is_file():
        return "fail", f"{path} missing; run doctor --build-denylist (C2/C3 runs refuse without it)"
    return "ok", f"{path} present"
