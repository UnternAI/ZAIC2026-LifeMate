from __future__ import annotations

import argparse
from decimal import Decimal
import json
from pathlib import Path
import sys

from .contracts.application import PreparationTask, TaskRecipe, read_application_recipe


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "plan", "run", "audit", "export"):
        item = commands.add_parser(command)
        item.add_argument("--recipe", required=True, type=Path)
        item.add_argument("--out", required=True, type=Path)
        item.add_argument("--inputs", type=Path)
        item.add_argument("--run", type=Path)
        item.add_argument("--env-file", type=Path)
        item.add_argument("--requests", type=int)
        item.add_argument("--tokens", type=int)
        item.add_argument("--usd", type=Decimal)
        if command == "run":
            item.add_argument("--execute", action="store_true")
    return parser


def _task_handler(task):
    if task == PreparationTask.TEACHER_PACKET:
        from .sources.packets import main
    elif task == PreparationTask.TEMPORAL_PACKET:
        from .sources.train_temporal import main
    elif task == PreparationTask.FIDELITY_PACKET:
        from .sources.train_fidelity import main
    elif task == PreparationTask.ALL_STEPS_PACKET:
        from .sources.sft_all_steps import main
    elif task == PreparationTask.EXTRA_TEMPORAL_PACKET:
        from .sources.sft_temporal_extra import main
    elif task == PreparationTask.NATIVE_ASR:
        from .runtime.asr.gip import main
    elif task == PreparationTask.ASR_LINEAGE:
        from .sources.asr.lineage import main
    elif task == PreparationTask.SOURCE_COVERAGE:
        from .sources.kinds import main
    elif task == PreparationTask.ASK_AUDIT:
        from .checks.ask import main
    elif task == PreparationTask.COMMIT_AUDIT:
        from .checks.commit import main
    elif task == PreparationTask.FREETEXT_AUDIT:
        from .checks.freetext import main
    elif task == PreparationTask.ASK_SCENARIOS:
        from .sources.curriculum.ask_ambiguous import main
    elif task == PreparationTask.SFT_BUILD:
        from .pipelines.release import prepare_sft as main
    elif task == PreparationTask.SFT_LAYER:
        from .pipelines.release import prepare_layer as main
    elif task == PreparationTask.STUDENT_CHECK:
        from .sft.student_check import main
    elif task == PreparationTask.TEACHER_HISTORY:
        from .evaluation.teacher_history import main
    elif task == PreparationTask.TEACHER_PILOT_REPORT:
        from .evaluation.teacher_pilot_report import main
    elif task == PreparationTask.V8_SAMPLE_PACKET:
        from .sources.sft_v8_sample import main
    elif task == PreparationTask.GENERALIZATION_AUDIT:
        from .sources.train_audit import main
    elif task == PreparationTask.TRAIN_REPAIR_PACKET:
        from .sources.train_repair import main
    elif task == PreparationTask.V84_PREFIX_PACKET:
        from .sources.v84_pilot import main
    elif task == PreparationTask.V8_FILL_PACKET:
        from .sources.sft_v8_fill import main
    elif task == PreparationTask.HINT_AB:
        from .evaluation.enrichment_ab import main
    else:
        raise ValueError("unsupported preparation task")
    return main


def _execute_task(recipe, args):
    if args.command == "plan" or (args.command == "run" and not args.execute):
        print(
            json.dumps(
                {
                    "pipeline": recipe.pipeline.value,
                    "task": recipe.task.value,
                    "physical_requests": 0,
                    "status": "planned",
                    "release_eligible": False,
                }
            )
        )
        return 0
    audits = {
        PreparationTask.SOURCE_COVERAGE,
        PreparationTask.ASR_LINEAGE,
        PreparationTask.TEACHER_HISTORY,
        PreparationTask.ASK_AUDIT,
        PreparationTask.COMMIT_AUDIT,
        PreparationTask.FREETEXT_AUDIT,
        PreparationTask.TEACHER_PILOT_REPORT,
        PreparationTask.HINT_AB,
        PreparationTask.GENERALIZATION_AUDIT,
    }
    expected = "audit" if recipe.task in audits else "prepare"
    if recipe.task == PreparationTask.STUDENT_CHECK and args.command == "audit":
        expected = "audit"
    if args.command != expected:
        raise ValueError(f"{recipe.task.value} is a {expected} task")
    parameters = dict(recipe.parameters)

    stdout_tasks = {PreparationTask.SOURCE_COVERAGE, PreparationTask.HINT_AB}
    if recipe.task not in stdout_tasks:
        parameters["out"] = str(args.out)
    recipe = recipe.model_copy(update={"parameters": parameters})
    if recipe.task in stdout_tasks:
        from contextlib import redirect_stdout
        from io import StringIO

        output = StringIO()
        with redirect_stdout(output):
            result = _task_handler(recipe.task)(recipe.arguments())
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output.getvalue())
        print(output.getvalue(), end="")
    else:
        result = _task_handler(recipe.task)(recipe.arguments())
    return int(result or 0)


def main(
    argv=None,
    *,
    owner_suite=None,
    job_owner_suite=None,
    runtime_factory=None,
    report_factory=None,
    native_runtime_inputs=None,
    improvement_ports=None,
    improvement_checkpointer=None,
    human_resolution=None,
):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.plan = args.command == "plan"
    args.execute = bool(getattr(args, "execute", False))
    try:
        raw = read_application_recipe(args.recipe)
        recipe_type = raw["recipe_type"]
        if recipe_type == "prompt_improvement":
            from .pipelines.improve import ImprovementRecipe, execute_improvement

            return execute_improvement(
                ImprovementRecipe.model_validate(raw),
                args,
                ports=improvement_ports,
                checkpointer=improvement_checkpointer,
                resolution=human_resolution,
            )
        if recipe_type == "preparation_task":
            return _execute_task(TaskRecipe.model_validate(raw), args)
        if recipe_type == "episode_diagnostic":
            from .contracts.diagnostic import DiagnosticRecipe
            from .pipelines.diagnose.runner import execute_diagnostic

            return execute_diagnostic(
                DiagnosticRecipe.model_validate(raw),
                args,
                runtime_inputs=native_runtime_inputs,
            )
        if recipe_type == "episode_curriculum":
            return _execute_curriculum(
                raw, args, native_runtime_inputs=native_runtime_inputs
            )
        if recipe_type == "native_operation":
            from .contracts.maintenance import NativeMaintenanceRecipe
            from .pipelines.maintenance import execute_maintenance

            return execute_maintenance(
                NativeMaintenanceRecipe.model_validate(raw),
                args,
                native_runtime_inputs=native_runtime_inputs,
            )
        if recipe_type == "supplied_job":
            from .pipelines.supplied.operator import execute

            return execute(args, owner_suite=job_owner_suite)
        if recipe_type == "verified_episode":
            from .contracts.recipes import load_recipe
            from .pipelines.bootstrap import apply_ceiling_overrides, execute_recipe

            if args.inputs is not None:
                from .pipelines.operator import execute

                return execute(args, owner_suite=owner_suite)
            recipe = apply_ceiling_overrides(
                load_recipe(args.recipe),
                requests=args.requests,
                tokens=args.tokens,
                usd=args.usd,
            )
            return execute_recipe(
                args,
                recipe,
                runtime_factory=runtime_factory,
                report_factory=report_factory,
            )
        raise ValueError(f"unsupported recipe_type: {recipe_type}")
    except (ValueError, OSError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
