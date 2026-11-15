from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Callable

from modules.datagen.sources.authored import flows as flow_lib
from modules.datagen.sources.authored import lints
from modules.datagen.sources.authored import tables
from modules.datagen.sources.authored import topup
from modules.datagen.sources.authored.pack import PackIssue

if TYPE_CHECKING:
    from modules.datagen.sources.authored.check import CheckState

Lint = Callable[["CheckState"], list[PackIssue]]


def _located(found: list[PackIssue], path: str) -> list[PackIssue]:

    return [i if i.path else i.model_copy(update={"path": path}) for i in found]


def app_lints(state: CheckState) -> list[PackIssue]:
    return [*lints.app_issues(state.pack), *lints.link_shape_issues(state.pack), *lints.wave_world_issues(state.pack)]


def _wave_plan(pack, key: str):

    plan = _slot_plan(pack, key)
    return plan if isinstance(plan, tables.SlotPlan) and (plan.wave or plan.topup) else None


def _session_results(res) -> list | None:

    sessions = (getattr(res, "report", None) or {}).get("sessions") or []
    if not sessions:
        return None
    s = sessions[0]
    out = [c.get("result") for turn in s.get("history", ()) for c in turn.get("calls", ())]
    return out + [c.get("result") for c in s.get("calls", ())]


def _asked(res) -> tuple[str, str] | None:
    for s in (getattr(res, "report", None) or {}).get("sessions") or ():
        if s.get("ask"):
            return s["ask"]["tool"], s["ask"]["param"]
    return None


def _paired_asked(state: CheckState, key: str) -> tuple[str, str] | None:

    family = getattr(getattr(state, "pack", None), "family", None)
    pairs = tables.topup_pairs(getattr(family, "topup", None))

    if key in pairs or "chain3_known" in getattr(_wave_plan(getattr(state, "pack", None), key), "rules", ()):
        return topup.target_of(state, key)
    paired = tables.WAVE_DERIVED_PAIRS.get(getattr(family, "wave", "W2"), {}).get(key)
    return _asked(state.slots.get(paired)) if paired else None


def _slot_plan(pack, key: str):

    try:
        plan = tables.plan_for(pack.family.table, key, pack.family.wave, getattr(pack.family, "topup", None))
    except (KeyError, ValueError, AttributeError):
        return key
    doc = (getattr(pack, "flows", None) or {}).get(key)
    return tables.flow_plan(plan, doc.flow) if isinstance(plan, tables.SlotPlan) and doc is not None else plan


def wave_voice_lint(state: CheckState) -> list[PackIssue]:

    pack = state.pack
    if pack.family is None or not pack.family.wave:
        return []
    report = lints.wave_voice_report(pack)
    if report["slots"]:
        state.notes.append(lints.wave_voice_line(report))
    return []


def _year(current_time: str | None) -> int | None:
    try:
        return int(str(current_time)[:4])
    except (TypeError, ValueError):
        return None


def install(registry: dict[str, list[Lint]]) -> None:

    for stage, found in LANE_LINTS.items():
        for lint in found:
            if lint not in registry.setdefault(stage, []):
                registry[stage].append(lint)
