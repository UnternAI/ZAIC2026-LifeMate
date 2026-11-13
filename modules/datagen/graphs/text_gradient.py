from __future__ import annotations

from typing import NotRequired, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from modules.datagen.contracts.core import canonical_hash
from modules.datagen.contracts.improvement import (
    DecisionRequest,
    ExperimentResult,
    HumanResolution,
    ImprovementRun,
    PromotionDecision,
)
from modules.datagen.contracts.text_gradient import (
    GradientMemoryEntry,
    PromptPatchProposal,
    PromptVersion,
    TextGradientContext,
    TextGradientFeedback,
    TextGradientRoundRecord,
)
from modules.datagen.graphs.improvement import ImprovementPorts, _check


class TextGradientPorts(ImprovementPorts, Protocol):
    async def validate_prompt(
        self, run, prompt: PromptVersion, operation_key: str
    ) -> bool:

        ...

    async def critic(
        self, context: TextGradientContext, operation_key: str
    ) -> tuple[TextGradientFeedback, ...]: ...

    async def optimize(
        self, context: TextGradientContext, operation_key: str
    ) -> PromptPatchProposal | DecisionRequest: ...


class TextGradientState(TypedDict):
    run: ImprovementRun
    prompt: PromptVersion
    round_index: NotRequired[int]
    memory: NotRequired[tuple[GradientMemoryEntry, ...]]
    records: NotRequired[tuple[TextGradientRoundRecord, ...]]
    candidates: NotRequired[tuple[PromptVersion, ...]]
    proposal: NotRequired[PromptPatchProposal]
    results: NotRequired[tuple[ExperimentResult, ...]]
    decision: NotRequired[PromotionDecision]
    request: NotRequired[DecisionRequest]
    route: NotRequired[str]
