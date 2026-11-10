from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from lmgen.harness.backends import BeforeSend, TeacherBackend
from lmgen.harness.loop import EpisodeIO, run_episode
from lmgen.schemas.work import LiveEnv, PublicSession, Rollout, Track

if TYPE_CHECKING:
    from lmgen.harness.adapter import RenderSpec
    from lmgen.providers.base import Effort, Provider

Role = Literal["solver", "rescue", "audit"]


@dataclass(frozen=True)
class Rung:


    profile: str
    effort: Literal["low", "high", "max"]
    k: int
    cells: Literal["all", "hard"] = "all"


@dataclass(frozen=True)
class SolveCtx:


    providers: Mapping[str, Provider]
    specs: Mapping[Track, RenderSpec]
    io: EpisodeIO
    tok: object
    solver_prompt: str
    critic_prompt: str
    critic_profile: str
    critic_effort: Effort
    rationale_mode: Literal["inline", "plan_then_call"]
    max_tokens: int
    budget_case: str
    role: Role = "solver"
    before_send: BeforeSend | None = None


async def blind_attempt(public: PublicSession, track: Track, rung: Rung, k: int, env: LiveEnv, ctx: SolveCtx,
                        attempt_id: str, *, rung_index: int = 0, prefix: Sequence[str] = (),
                        prefix_sha1: Sequence[str] = ()) -> Rollout:

    provider = ctx.providers[rung.profile]
    backend = TeacherBackend(provider, rung.effort, ctx.max_tokens, ctx.rationale_mode, ctx.solver_prompt, ctx.tok,
                             ctx.io.ledger, attempt_id, case=ctx.budget_case, before_send=ctx.before_send)
    return await run_episode(public, env, backend, ctx.specs[track], attempt_id=attempt_id, io=ctx.io, prefix=prefix,
                             prefix_sha1=prefix_sha1, rung=rung_index, k=k, role=ctx.role,
                             profile=provider.profile.name)
