from __future__ import annotations

from typing import Literal

from pydantic import model_validator

from modules.datagen.contracts.core import canonical_hash
from modules.datagen.contracts.text_gradient import PromptVersion
from modules.datagen.graphs.text_gradient import build_text_gradient_graph
from modules.datagen.pipelines.improve import (
    ImprovementRecipe,
    ImprovementWorkflow,
    _execute_improvement,
)


class TextGradientRecipe(ImprovementRecipe):
    strategy: Literal["textual_gradient"] = "textual_gradient"
    prompt: PromptVersion


class TextGradientWorkflow(ImprovementWorkflow):


    def __init__(self, *, ports, checkpointer, out, prompt: PromptVersion):
        self.prompt = PromptVersion.model_validate(prompt)
        super().__init__(
            ports=ports,
            checkpointer=checkpointer,
            out=out,
            graph_builder=build_text_gradient_graph,
        )

    def _initial_state(self, run):
        return {"run": run, "prompt": self.prompt}


    @staticmethod
    def _report(run, state, tasks):
        report = ImprovementWorkflow._report(run, state, tasks)
        report.update(
            strategy="textual_gradient",
            prompt=PromptVersion.model_validate(state["prompt"]).model_dump(
                mode="json"
            ),
            memory=[entry.model_dump(mode="json") for entry in state.get("memory", ())],
            candidates=[
                candidate.model_dump(mode="json")
                for candidate in state.get("candidates", ())
            ],
        )
        return report


def execute_text_gradient(
    recipe, args, *, ports=None, checkpointer=None, resolution=None
):

    recipe = TextGradientRecipe.model_validate(recipe.model_dump(mode="python"))
    return _execute_improvement(
        recipe,
        args,
        ports=ports,
        checkpointer=checkpointer,
        resolution=resolution,
        workflow_factory=TextGradientWorkflow,
        workflow_kwargs={"prompt": recipe.prompt},
    )
