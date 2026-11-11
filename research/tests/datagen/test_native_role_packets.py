import asyncio
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

from modules.datagen.pipelines.native.workflow import SlotWorkflow, Solved


def test_standard_workflow_uses_the_source_critic_with_a_bound_attempt_key():
    bound = []
    accepted = NS(attempt_id="attempt", turns=())
    unit = NS(
        case=NS(gold=NS(behaviour="ask"), public=object()),
        track="asr",
        solve=NS(accepted=accepted),
    )
    ledger = NS(bind_attempt=lambda *args: bound.append(args))
    critic_context = object()
    ctx = NS(
        ledger=ledger,
        cfg=NS(roles=NS(audit=NS(frac=0, provider="unused"))),
        providers={},
    )

    async def source_critic(public, track, context, rollout, *, key):
        assert bound == [("attempt/critic", "slot")]
        assert (
            public is unit.case.public
            and context is critic_context
            and rollout is accepted
        )
        assert track == "asr" and key == "attempt/critic"
        return "observed-review"

    workflow = object.__new__(SlotWorkflow)
    workflow.ctx, workflow.src = ctx, NS(critic_for=source_critic)
    with (
        patch(
            "modules.datagen.pipelines.native.workflow.solve_ctx",
            return_value=critic_context,
        ),
        patch(
            "modules.datagen.pipelines.native.workflow.critique", AsyncMock()
        ) as stock,
    ):
        asyncio.run(
            workflow.audit(Solved(slot=NS(plan_id="slot"), units=[unit], dropped=[]))
        )
    assert unit.critic == "observed-review"
    assert workflow.source_critic_hook is True
    stock.assert_not_awaited()
