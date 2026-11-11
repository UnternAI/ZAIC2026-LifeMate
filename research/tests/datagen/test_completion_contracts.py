from hashlib import sha256
import json

import pytest

from modules.datagen.thinking.agent import agent_completion, completion as legacy_agent
from modules.datagen.thinking.graphs import completion as graph
from modules.datagen.thinking.model.completion import (
    CompletionObligation, CompletionReview, CompletionTrace, CompletionVerdict,
)


def test_historical_completion_imports_resolve_to_the_same_contracts_and_agent():
    assert legacy_agent.CompletionVerdict is CompletionVerdict
    assert legacy_agent.CompletionReview is graph.CompletionReview is CompletionReview
    assert legacy_agent.CompletionObligation is graph.CompletionObligation is CompletionObligation
    assert graph.CompletionTrace is CompletionTrace
    assert legacy_agent.specialize_completion is agent_completion.specialize_completion
