from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from langgraph.types import Command
from workflows import Workflow, step
from workflows.events import Event, StartEvent, StopEvent

from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.improvement import HumanResolution, ImprovementRun
from modules.datagen.graphs.improvement import build_improvement_graph


class ImprovementRecipe(Contract):
    version: Literal["4"] = "4"
    recipe_type: Literal["prompt_improvement"] = "prompt_improvement"
    pipeline: Literal["diagnose"] = "diagnose"
    run: ImprovementRun


class AdmittedRun(Event):
    run: ImprovementRun
    resolution: HumanResolution | None = None


class AssessedRun(Event):
    report: dict


class ImprovementWorkflow(Workflow):


    def __init__(
        self, *, ports, checkpointer, out: Path, graph_builder=build_improvement_graph
    ):
        super().__init__(timeout=None)

        self.graph = graph_builder(ports, checkpointer=checkpointer)
        self.out = Path(out)

    def _initial_state(self, run):
        return {"run": run}


    @step
    async def admit(self, ev: StartEvent) -> AdmittedRun:
        run = ImprovementRun.model_validate(ev.run)
        raw = ev.get("resolution")
        resolution = HumanResolution.model_validate(raw) if raw is not None else None
        return AdmittedRun(run=run, resolution=resolution)


    @staticmethod
    def _report(run, state, tasks):
        def dump(value):
            return (
                value.model_dump(mode="json") if hasattr(value, "model_dump") else value
            )

        interrupts = [dump(item.value) for task in tasks for item in task.interrupts]
        return {
            "run_identity": run.identity,
            "status": "human_decision_required" if interrupts else "complete",
            "decision": dump(state.get("decision")),
            "rounds": [dump(record) for record in state.get("records", ())],
            "interrupts": interrupts,
            "release_eligible": False,
        }

    @step
    async def report(self, ev: AssessedRun) -> StopEvent:
        self.out.parent.mkdir(parents=True, exist_ok=True)

        from tempfile import NamedTemporaryFile

        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self.out.parent,
            prefix=self.out.name + ".",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(ev.report, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary.replace(self.out)
        return StopEvent(result=ev.report)


def execute_improvement(
    recipe, args, *, ports=None, checkpointer=None, resolution=None
):
    return _execute_improvement(
        recipe,
        args,
        ports=ports,
        checkpointer=checkpointer,
        resolution=resolution,
        workflow_factory=ImprovementWorkflow,
    )
