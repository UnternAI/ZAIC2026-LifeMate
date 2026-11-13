from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Callable

from modules.datagen.sources.authored import flows as flow_lib
from modules.datagen.sources.authored import lints
from modules.datagen.sources.authored import tables
from modules.datagen.sources.authored.pack import PackIssue

if TYPE_CHECKING:
    from modules.datagen.sources.authored.check import CheckState

Lint = Callable[["CheckState"], list[PackIssue]]


def _located(found: list[PackIssue], path: str) -> list[PackIssue]:

    return [i if i.path else i.model_copy(update={"path": path}) for i in found]


def app_lints(state: CheckState) -> list[PackIssue]:
    return [*lints.app_issues(state.pack), *lints.link_shape_issues(state.pack)]


def _slot_plan(pack, key: str):

    try:
        return tables.plan_for(pack.family.table, key)
    except (KeyError, ValueError, AttributeError):
        return key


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
