from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass
from dataclasses import field
from functools import lru_cache
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import Literal
from typing import Mapping
from typing import Sequence

from modules.datagen.contracts.native import GateResult
from modules.datagen.contracts.native import canonical_hash
from modules.datagen.contracts.episodes.work import ASK_TOOL as ASK

if TYPE_CHECKING:
    from modules.datagen.runtime.configuration import GatesCfg
    from modules.datagen.runtime.storage.episode_store.blobs import BlobStore
    from modules.datagen.contracts.episodes.work import LiveEnv
    from modules.datagen.contracts.episodes.work import RoundCapture
    from modules.datagen.contracts.episodes.work import Track

SPEECH_VERIFY = "speech.verify"
Status = Literal["pass", "fail", "unknown"]


@lru_cache(maxsize=None)
def _source_hash(fn: Callable[..., Any]) -> str:
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):
        src = getattr(fn, "__qualname__", repr(fn))
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


@dataclass
class GateCtx:


    cfg: GatesCfg
    blobs: BlobStore
    calc: Any = None
    speech: Callable[[Any, "Track"], dict[str, str]] | None = (
        None
    )
    lb_score: Callable[..., float] | None = (
        None
    )
    served_models: Mapping[str, str] = field(
        default_factory=dict
    )
    critic: Any = None
    token_count: Callable[[str], int] | None = None
    row_tokens: Sequence[int] | None = (
        None
    )
    replay_hash: str | None = None
    row_renderer: str | None = None
    pinned_renderer: str | None = None
    deny: Any = None
    to_real: Callable[[str, dict], tuple[str, dict]] | None = (
        None
    )
    real_catalog: Mapping | None = None
    wire_names: frozenset[str] = (
        frozenset()
    )
    train_texts: Sequence[str] = ()
    accepted_texts: Sequence[str] = ()
    solver_hints: tuple[str, ...] = ()
    external: Mapping[str, GateResult] = field(
        default_factory=dict
    )

    recovery_runtime: Any = None
    recovery_world: Any = None
    recovery_installed: tuple[str, ...] = ()


@dataclass(frozen=True)
class TurnCtx:


    gctx: GateCtx
    capture: "RoundCapture"
    tools: Mapping[str, dict]
    env: "LiveEnv | None" = None


def make_result(
    ctx: GateCtx,
    name: str,
    status: Status,
    reasons: Sequence[str],
    evidence: Any,
    checker: Callable[..., Any],
    criteria: Any = None,
    *,
    applicability: Any = None,
) -> GateResult:

    ref = ctx.blobs.put({"gate": name, "evidence": evidence}, "gate")
    app = (
        ctx.blobs.put({"gate": name, "applicability": applicability}, "applicability")
        if applicability is not None
        else None
    )
    return GateResult(
        name=name,
        status=status,
        reason_codes=tuple(reasons) or ("ok",),
        input_hash=canonical_hash(evidence),
        checker_hash=_source_hash(checker),
        criteria_hash=canonical_hash(criteria or {}),
        evidence_refs=(ref,),
        applicability_ref=app,
    )


def unknown(
    ctx: GateCtx,
    name: str,
    reason: str,
    checker: Callable[..., Any],
    evidence: Any = None,
) -> GateResult:
    return make_result(
        ctx,
        name,
        "unknown",
        [reason],
        evidence if evidence is not None else {"reason": reason},
        checker,
    )


def tool_map(catalog: Mapping) -> dict[str, dict]:

    if "apps" in catalog:
        out = {t["name"]: t for a in catalog["apps"] for t in a.get("tools", [])}
    else:
        out = dict(catalog)
    out.setdefault(ASK, {"name": ASK, "kind": "meta"})
    return out


def kind_of(tools: Mapping[str, dict], name: str | None) -> str | None:

    if name is None:
        return None
    if name == ASK:
        return "meta"
    return (tools.get(name) or {}).get("kind")


def trained_turns(rollout: Any) -> list[Any]:

    return [t for t in rollout.turns if t.round >= rollout.prefix_rounds]
