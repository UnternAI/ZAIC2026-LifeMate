import asyncio
from dataclasses import dataclass, field

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from modules.datagen.contracts.core import canonical_hash
from modules.datagen.contracts.improvement import (
    CandidateProposal,
    CriterionResult,
    DecisionRequest,
    ExperimentResult,
    Hypothesis,
    ImprovementPolicy,
    ImprovementRun,
)
from modules.datagen.graphs.improvement import build_improvement_graph


def digest(value):
    return canonical_hash(value)


def run_spec():
    return ImprovementRun(
        run_id="invented",
        control_version=digest("control"),
        checker_hash=digest("checker"),
        runtime_hash=digest("runtime"),
        model_profile_hash=digest("model"),
        tuning_cohort_hash=digest("tune"),
        validation_cohort_hash=digest("validate"),
        split_receipt_hash=digest("split"),
        policy=ImprovementPolicy(required_criteria=("intent", "ask", "state")),
    )


@dataclass
class Ports:
    fail_stage: str | None = None
    unknown: bool = False
    drift: bool = False
    allow: bool = True
    human: bool = False
    contexts: list = field(default_factory=list)
    stages: list = field(default_factory=list)
    admissions: list = field(default_factory=list)
    promotions: list = field(default_factory=list)

    async def admit_round(self, run, index, operation_key):
        self.admissions.append((index, operation_key))
        return self.allow


    async def promote(self, decision, operation_key):
        self.promotions.append((decision, operation_key))


def test_promotes_only_after_all_stages():
    ports = Ports()
    state = invoke(ports)
    assert [s for s, _ in ports.stages] == ["preflight", "tuning", "validation"]
    assert state["decision"].outcome == "promoted"
    assert state["decision"].rollback_version == run_spec().control_version
    assert len(ports.promotions) == 1
    assert len(ports.contexts) == 1


def test_regression_never_promotes_and_stops_at_three_rounds():
    ports = Ports(fail_stage="tuning")
    state = invoke(ports)
    assert state["decision"].outcome == "kept_control"
    assert len(ports.contexts) == 3
    assert len(state["records"]) == 3
    assert not ports.promotions
    assert all(
        result.stage != "validation"
        for context in ports.contexts
        for result in context.previous_tuning_results
    )


def test_holdout_failure_never_flows_back_to_optimizer():
    ports = Ports(fail_stage="validation")
    state = invoke(ports)
    assert state["decision"].reason == "regression"
    assert len(ports.contexts) == 1
    assert not ports.promotions


def test_unknown_evidence_cannot_pass():
    ports = Ports(unknown=True)
    state = invoke(ports)
    assert state["decision"].outcome == "kept_control"
    assert all(record.outcome == "inconclusive" for record in state["records"])
    assert not ports.promotions


def test_gate_drift_blocks_before_tuning():
    ports = Ports(drift=True)
    state = invoke(ports)
    assert state["decision"].reason == "evidence_identity_mismatch"
    assert len(ports.stages) == 1


def test_budget_denial_dispatches_nothing():
    ports = Ports(allow=False)
    state = invoke(ports)
    assert state["decision"].outcome == "blocked"
    assert not ports.contexts and not ports.stages and not ports.promotions


def test_human_interrupt_resume_does_not_repeat_proposal():

    asyncio.run(scenario())


def test_requires_checkpoint_and_fixed_policy():
    with pytest.raises(ValueError):
        build_improvement_graph(Ports(), checkpointer=None)
    with pytest.raises(ValueError):
        ImprovementPolicy(required_criteria=("intent",), max_rounds=4)
    with pytest.raises(ValueError):
        ImprovementPolicy(required_criteria=("intent",), language_policy="english")
