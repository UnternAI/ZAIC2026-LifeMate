import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ConfigDict

import modules.datagen.evaluation.repair_triage as t
from modules.datagen.agents.native.writers import AuthorRepairFeedback
from modules.datagen.agents.native.writers import WriterCtx
from modules.datagen.agents.native.writers import run_author_escalating
from modules.datagen.runtime.configuration import WriterCfg
from modules.datagen.sources.curriculum.blueprint import FeedbackIssue


def gate(name, *codes, status="fail"):
    return {"name": name, "status": status, "reason_codes": list(codes)}


class Draft(BaseModel):
    model_config = ConfigDict(frozen=True)
    version: int
    effort: str


class FakeLedger:
    def __init__(self):
        self.receipts = {}

    def author_receipt(self, key, index):
        return self.receipts.get((key, index))

    def record_author_receipt(self, key, index, doc):
        self.receipts[(key, index)] = doc


def ctx():
    return WriterCtx(SimpleNamespace(ledger=FakeLedger()), "slot/request_act")


def test_no_escalation_keeps_the_old_bounded_behaviour():
    calls = []

    def make_write(wctx):
        async def write(feedback):
            calls.append(wctx.key)
            return Draft(version=len(calls), effort=wctx.effort)

        return write

    res = asyncio.run(
        run_author_escalating(make_write, lambda d: [FeedbackIssue(code="x", message="x")], ctx(), max_rounds=3)
    )
    assert not res.ok and calls == ["slot/request_act"] * 3


def test_escalation_never_resubmits_a_rejected_candidate():
    def make_write(wctx):
        async def write(feedback):
            return Draft(version=1, effort="low")

        return write

    res = asyncio.run(
        run_author_escalating(
            make_write,
            lambda d: [FeedbackIssue(code="x", message="x")],
            ctx(),
            max_rounds=3,
            escalation=SimpleNamespace(versions=2, effort="high"),
        )
    )
    assert not res.ok and res.stop_reason == "repeated_candidate"


def _flow():
    from modules.datagen.pipelines.native.workflow import SlotWorkflow

    flow = SlotWorkflow.__new__(SlotWorkflow)
    flow.ctx = SimpleNamespace(ledger=SimpleNamespace(attempts_for=lambda plan_id: []))
    flow.src = SimpleNamespace(required_gates=lambda case, behaviour: ())
    return flow
