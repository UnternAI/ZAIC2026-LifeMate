from __future__ import annotations

from copy import deepcopy
from uuid import uuid4

from pydantic import Field

from modules.datagen.contracts.core import CaseVersion
from modules.datagen.contracts.core import CaseDraftGen
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import DecisionGen
from modules.datagen.contracts.core import SolverAttempt
from modules.datagen.contracts.core import VisiblePacket
from modules.datagen.contracts.core import render_field_spec


class TurnPrefix(Contract):


    attempt: SolverAttempt
    turn_index: int = Field(ge=0)


def _context(case: CaseVersion) -> dict:
    source = case.context
    result = {
        key: deepcopy(source[key])
        for key in ("current_time", "timezone")
        if key in source
    }
    for key, fields in (
        ("location", ("lat", "lng")),
        ("user_profile", ("name", "home_address", "work_address", "city")),
    ):
        value = source.get(key)
        if isinstance(value, dict):
            result[key] = {
                field: deepcopy(value[field]) for field in fields if field in value
            }
    apps = source.get("installed_apps")
    if isinstance(apps, dict):
        result["installed_apps"] = {
            name: {"tools": deepcopy(app["tools"])}
            for name, app in apps.items()
            if isinstance(app, dict) and isinstance(app.get("tools"), list)
        }
    return result


def _observations(
    case: CaseVersion, attempt: SolverAttempt | None, *, before: int | None = None
) -> tuple:
    if attempt is None:
        return ()
    if attempt.slot_id != case.slot_id:
        raise ValueError("prefix belongs to another case slot")
    decisions = attempt.decisions if before is None else attempt.decisions[:before]
    observations = []
    for index, evidence in enumerate(decisions):
        if evidence.turn_index != index:
            raise ValueError("prefix decisions must be contiguous and ordered")
        if evidence.observation is None:


            if before is not None or index != len(decisions) - 1:
                raise ValueError("a preceding observation is unavailable")
        else:
            if evidence.observation_ref is None:
                raise ValueError("observation has no retained evidence reference")
            observations.append(deepcopy(evidence.observation))
    return tuple(observations)


def _packet(
    role: str, case: CaseVersion, context: dict, observations: tuple
) -> VisiblePacket:
    return VisiblePacket(
        packet_id=uuid4().hex,
        role=role,
        request=case.request,
        context=context,
        catalog=deepcopy(case.catalog),
        history=_history(case, retained_only=role in {"solver", "causal_reviewer"}),
        observations=observations,
    )


def project_solver(
    case: CaseVersion, prefix: SolverAttempt | None = None
) -> VisiblePacket:

    context = _context(case)
    context.update(
        role_instructions=SOLVER_INSTRUCTIONS,
        field_guide=render_field_spec(DecisionGen),
    )
    return _packet("solver", case, context, _observations(case, prefix))
