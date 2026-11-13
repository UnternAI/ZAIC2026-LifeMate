from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Literal

from modules.datagen.runtime.episode.backends import BeforeSend
from modules.datagen.runtime.episode.backends import TeacherBackend
from modules.datagen.graphs.native_episode import EpisodeIO
from modules.datagen.graphs.native_episode import run_episode
from modules.datagen.contracts.episodes.work import LiveEnv
from modules.datagen.contracts.episodes.work import PublicSession
from modules.datagen.contracts.episodes.work import Rollout
from modules.datagen.contracts.episodes.work import Track

if TYPE_CHECKING:
    from modules.datagen.runtime.episode.adapter import RenderSpec
    from modules.datagen.runtime.providers.base import Effort
    from modules.datagen.runtime.providers.base import Provider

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
    specs: Mapping[
        Track, RenderSpec
    ]
    io: EpisodeIO
    tok: object
    solver_prompt: str
    critic_prompt: str
    critic_profile: str
    critic_effort: Effort
    rationale_mode: Literal["inline", "plan_then_call", "native"]
    max_tokens: int
    budget_case: str
    role: Role = "solver"
    before_send: BeforeSend | None = (
        None
    )
    solver_rules: str | None = None


async def blind_attempt(
    public: PublicSession,
    track: Track,
    rung: Rung,
    k: int,
    env: LiveEnv,
    ctx: SolveCtx,
    attempt_id: str,
    *,
    rung_index: int = 0,
    prefix: Sequence[str] = (),
    prefix_sha1: Sequence[str] = (),
) -> Rollout:

    provider = ctx.providers[rung.profile]
    backend = TeacherBackend(
        provider,
        rung.effort,
        ctx.max_tokens,
        ctx.rationale_mode,
        ctx.solver_prompt,
        ctx.tok,
        ctx.io.ledger,
        attempt_id,
        case=ctx.budget_case,
        before_send=ctx.before_send,
        system_rules=ctx.solver_rules,
    )
    return await run_episode(
        public,
        env,
        backend,
        ctx.specs[track],
        attempt_id=attempt_id,
        io=ctx.io,
        prefix=prefix,
        prefix_sha1=prefix_sha1,
        rung=rung_index,
        k=k,
        role=ctx.role,
        profile=provider.profile.name,
    )
