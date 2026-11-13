import asyncio
from dataclasses import dataclass, field

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from modules.datagen.contracts.core import canonical_hash as digest
from modules.datagen.contracts.improvement import (
    CriterionResult,
    ExperimentResult,
    Hypothesis,
    ImprovementPolicy,
    ImprovementRun,
)
from modules.datagen.contracts.text_gradient import (
    FewShotProvenance,
    PromptComponent,
    PromptComponentPatch,
    PromptPatchProposal,
    PromptVersion,
    TextGradientContext,
    TextGradientFeedback,
)
from modules.datagen.graphs.text_gradient import build_text_gradient_graph


@dataclass
class Ports:
    fail_stage: str | None = None
    repeat: bool = False
    gate_drift: bool = False
    hidden_marker: str = "hidden-a"
    contexts: list = field(default_factory=list)
    critic_contexts: list = field(default_factory=list)
    stages: list = field(default_factory=list)
    keys: list = field(default_factory=list)
    promotions: list = field(default_factory=list)
    allow: bool = True
    preserve: bool = True
    source_qualified: bool = True

    async def validate_prompt(self, run, prompt, operation_key):

        return self.source_qualified

    async def admit_round(self, run, index, operation_key):
        self.keys.append(operation_key)
        return self.allow

    async def critic(self, ctx, operation_key):
        self.keys.append(operation_key)
        self.critic_contexts.append(ctx)
        result = (feedback(ctx),)
        if self.preserve:
            result += (feedback(ctx, component="self_check", status="pass"),)
        return result


    async def promote(self, decision, operation_key):
        self.keys.append(operation_key)
        self.promotions.append(decision)


def invoke(ports):

    return asyncio.run(scenario())


def test_promotes_composed_prompt_after_all_criteria_and_persists_operation_keys():
    ports = Ports()
    state = invoke(ports)
    assert ports.stages == ["preflight", "tuning", "validation"]
    assert state["decision"].outcome == "promoted"
    assert len(ports.keys) == len(set(ports.keys)) == 7
    assert (
        state["proposal"].apply(prompt()).identity == state["decision"].selected_version
    )
    assert {m.feedback.status for m in state["memory"]} == {"pass", "fix"}
    assert state["records"][0].model_dump()["proposal"]["patches"]


def test_unqualified_source_stops_before_model_or_budget_ports():
    ports = Ports(source_qualified=False)
    state = invoke(ports)
    assert state["decision"].reason == "prompt_source_not_qualified"
    assert not ports.keys and not ports.contexts and not ports.critic_contexts


def test_failed_tuning_appends_feedback_and_stops_at_three_rounds():
    ports = Ports(fail_stage="tuning")
    state = invoke(ports)
    assert state["decision"].selected_version == prompt().identity
    assert state["decision"].reason == "round_budget_exhausted"
    assert len(state["records"]) == 3
    assert len(state["memory"]) == 6
    assert len(ports.contexts[0].memory) == 2
    assert len(ports.contexts[1].memory) == 4
    assert ports.contexts[1].memory[:2] == ports.contexts[0].memory
    assert all(
        r.stage != "validation"
        for c in ports.contexts
        for r in c.previous_tuning_results
    )
    assert not ports.promotions


def test_repeated_fix_cannot_pingpong_or_spend_another_evaluation():
    ports = Ports(fail_stage="tuning", repeat=True)
    state = invoke(ports)
    assert state["decision"].reason == "repeated_fix_or_regression"
    assert ports.stages == ["preflight", "tuning"]
    assert len(state["memory"]) == 4


def test_useful_component_can_be_retained_while_composing_a_new_fix():
    class CompositionPorts(Ports):
        async def critic(self, ctx, operation_key):
            self.keys.append(operation_key)
            self.critic_contexts.append(ctx)
            return (
                feedback(ctx),
                feedback(ctx, component="self_check", status="fix"),
            )


        async def evaluate(self, run, proposal, stage, operation_key):
            result = await super().evaluate(run, proposal, stage, operation_key)
            return result.model_copy(update={"objective_improved": stage != "tuning" or len(proposal.patches) == 2})

    ports = CompositionPorts()
    state = invoke(ports)
    assert state["decision"].outcome == "promoted"
    assert len(state["candidates"]) == 2
    assert state["candidates"][0].components[0] == state["candidates"][1].components[0]
    assert ports.stages == ["preflight", "tuning", "preflight", "tuning", "validation"]


def test_gate_drift_is_terminal_and_budget_denial_dispatches_nothing():
    ports = Ports(gate_drift=True)
    assert invoke(ports)["decision"].reason == "evidence_identity_mismatch"
    assert ports.stages == ["preflight"]
    denied = Ports(allow=False)
    assert invoke(denied)["decision"].outcome == "blocked"
    assert not denied.contexts and not denied.critic_contexts and not denied.stages


def test_requires_checkpoint_and_fixed_round_bound():
    with pytest.raises(ValueError):
        build_text_gradient_graph(Ports(), checkpointer=None)
    with pytest.raises(ValueError):
        ImprovementPolicy(required_criteria=("grounding",), max_rounds=4)


def test_checkpoint_resume_preserves_feedback_and_replays_same_operation_key():
    class CrashAfterPersist(Ports):
        def __init__(self):
            super().__init__()
            self.captured = {}
            self.calls = []
            self.crashed = False


    asyncio.run(scenario())


def test_regression_and_missing_criteria_retain_control_without_hidden_evaluation():
    class Regression(Ports):
        async def evaluate(self, run, proposal, stage, operation_key):
            result = await super().evaluate(run, proposal, stage, operation_key)
            return result.model_copy(update={"unauthorized_writes_delta": 1})

    ports = Regression()
    result = invoke(ports)
    assert result["decision"].outcome == "kept_control"
    assert all(r.reason == "regression" for r in result["records"])
    assert ports.stages == ["preflight"] * 3

    class Missing(Ports):
        async def evaluate(self, run, proposal, stage, operation_key):
            result = await super().evaluate(run, proposal, stage, operation_key)
            return result.model_copy(update={"criteria": result.criteria[:1]})

    ports = Missing()
    result = invoke(ports)
    assert result["decision"].selected_version == prompt().identity
    assert all(r.reason == "incomplete_criteria" for r in result["records"])
    assert not ports.promotions
