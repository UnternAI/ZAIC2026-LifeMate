import asyncio
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.diagnostic import DiagnosticRecipe


class _Run(Contract):
    name: str = "offline-admission-test"
    pilot_slots: int = 2


class _Settings(Contract):
    budget: _Budget = _Budget()
    run: _Run = _Run()


def test_standard_solver_binds_before_constructing_a_teacher_context():
    from modules.datagen.pipelines.native.ladder import run_attempt

    bound = []
    ctx = SimpleNamespace(
        ledger=SimpleNamespace(bind_attempt=lambda *args: bound.append(args))
    )

    class StopAfterBinding(Exception):
        pass

    with patch(
        "modules.datagen.pipelines.native.ladder.solve_ctx",
        side_effect=StopAfterBinding,
    ):
        with pytest.raises(StopAfterBinding):
            asyncio.run(
                run_attempt(
                    ctx,
                    object(),
                    "text",
                    object(),
                    0,
                    plan_id="slot",
                    attempt_id="attempt",
                    rung_index=0,
                    role="solver",
                    external={},
                )
            )
    assert bound == [("attempt", "slot")]


def test_standard_critic_binds_before_constructing_its_context():
    from modules.datagen.pipelines.native.workflow import SlotWorkflow, Solved

    bound = []
    ctx = SimpleNamespace(
        ledger=SimpleNamespace(bind_attempt=lambda *args: bound.append(args)),
        cfg=SimpleNamespace(roles=SimpleNamespace(audit=object())),
    )
    workflow = object.__new__(SlotWorkflow)
    workflow.ctx = ctx
    unit = SimpleNamespace(
        case=SimpleNamespace(gold=SimpleNamespace(behaviour="ask"), public=object()),
        track="asr",
        solve=SimpleNamespace(accepted=SimpleNamespace(attempt_id="attempt")),
    )

    class StopAfterBinding(Exception):
        pass

    with patch(
        "modules.datagen.pipelines.native.workflow.solve_ctx",
        side_effect=StopAfterBinding,
    ):
        with pytest.raises(StopAfterBinding):
            asyncio.run(
                workflow.audit(
                    Solved(
                        slot=SimpleNamespace(plan_id="slot"), units=[unit], dropped=[]
                    )
                )
            )
    assert bound == [("attempt/critic", "slot")]


def test_no_call_critic_forwards_the_explicit_verifier_binding():
    from modules.datagen.agents.critic_visibility import critique_with_observations

    public, context = object(), object()
    critic = AsyncMock(return_value="reviewed")
    with patch("modules.datagen.agents.native.critic.critique", critic):
        result = asyncio.run(
            critique_with_observations(
                public,
                "text",
                context,
                SimpleNamespace(terminal="no_call"),
                key="attempt/verifier",
            )
        )
    assert result == "reviewed"
    critic.assert_awaited_once_with(public, "text", context, key="attempt/verifier")
