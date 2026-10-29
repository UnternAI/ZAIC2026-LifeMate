from __future__ import annotations

import core_common
from backends import GoldBackend
from lifemate import run_episode


def run(sample, env, catalog, ctx):
    return run_episode(sample, env, catalog, ctx.request_text, backend=GoldBackend(sample, "json"),
                       max_rounds=ctx.max_rounds, deadline_s=ctx.deadline_s, checks=ctx.checks, prompt=ctx.prompt,
                       date_table=ctx.date_table)
