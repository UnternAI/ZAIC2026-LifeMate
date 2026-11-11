import json
from types import SimpleNamespace

import pytest

pytest.importorskip("lmgen")
from modules.datagen.thinking.agent.prompt_packs import PromptPackPolicy
from modules.datagen.thinking.prompts import DataLane, PackExclusions


class Renderer:
    def __init__(self):
        self.calls = []

    def render(self, messages, tools):
        self.calls.append((messages, tools))
        return json.dumps({"messages": messages, "tools": tools}, sort_keys=True)

    def count_tokens(self, text):

        return len(text.encode())


def policy(renderer, **kwargs):
    return PromptPackPolicy(
        renderer,
        DataLane.SYNTHESIZE,
        ("required_inputs",),
        PackExclusions(
            current_id="current",
            families=("current-family",),
            lineages=("current-lineage",),
        ),
        max_prompt_tokens=20000,
        **kwargs,
    )


def test_exclusion_roster_required_before_any_render():
    renderer = Renderer()
    for exclusions in (
        PackExclusions(),
        PackExclusions(current_id="c", families=("f",)),
        PackExclusions(current_id="c", lineages=("l",)),
    ):
        with pytest.raises(ValueError, match="exclusions"):
            PromptPackPolicy(
                renderer, DataLane.SYNTHESIZE, ("required_inputs",), exclusions
            )
    assert renderer.calls == []
