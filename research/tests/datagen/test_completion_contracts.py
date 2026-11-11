from hashlib import sha256
import json

import pytest

import modules.datagen.agents.completion as agent_completion
import modules.datagen.graphs.completion as graph
from modules.datagen.contracts.completion import CompletionObligation
from modules.datagen.contracts.completion import CompletionReview
from modules.datagen.contracts.completion import CompletionTrace
from modules.datagen.contracts.completion import CompletionVerdict


def test_completion_agent_and_graph_consume_the_canonical_contracts():
    assert agent_completion.CompletionVerdict is CompletionVerdict
    assert (
        agent_completion.CompletionReview is graph.CompletionReview is CompletionReview
    )
    assert graph.CompletionObligation is CompletionObligation
    assert graph.CompletionTrace is CompletionTrace
    assert CompletionVerdict.__module__ == "modules.datagen.contracts.completion"
    assert (
        agent_completion.specialize_completion.__module__
        == "modules.datagen.agents.completion"
    )
