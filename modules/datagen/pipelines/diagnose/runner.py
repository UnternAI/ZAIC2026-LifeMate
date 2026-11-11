from __future__ import annotations

import asyncio
from decimal import Decimal
import hashlib
import json
from pathlib import Path

from modules.datagen.contracts.diagnostic import (
    DiagnosticCohort,
    DiagnosticComparison,
    DiagnosticRecipe,
)
from modules.datagen.contracts.native import canonical_hash
from modules.datagen.pipelines.operations.run import build_ctx
from modules.datagen.runtime.configuration import load_config
from modules.datagen.pipelines.native.runner import halt_watch
from modules.datagen.runtime.storage.episode_store.db import BudgetExhausted
from modules.datagen.runtime.episode.backends import Halted
from modules.datagen.runtime.providers.base import ProviderError
from modules.datagen.sources.curriculum.policy import TERMINAL_NOTE_INSTRUCTION
from modules.datagen.pipelines.diagnose.configuration import (
    ARMS,
    TUNED_ASSISTED,
    comparison_arms,
    diagnostic_identity,
    diagnostic_run_name,
    source_fingerprint,
    _measure_insight_requests,
)
from modules.datagen.pipelines.diagnose.cohort import (
    build_source,
    eligible_units,
    frozen_preflight,
)
from modules.datagen.pipelines.diagnose.scoring import (
    score_effect,
    _completion_condition,
)
from modules.datagen.pipelines.diagnose.report import (
    summarize,
    _comparison_footer,
    build_report,
    compact_footer,
    report_status,
)
from modules.datagen.pipelines.diagnose.workflow import EpisodeDiagnosticWorkflow


def source_gate_hash(source, frozen_run):
    native = getattr(getattr(source, "manifest", None), "source_gate_hash", None)
    if native is not None:
        return native
    if frozen_run is not None and frozen_run.is_dir():
        manifest = frozen_run / "manifest.json"
        if manifest.exists():
            return json.loads(manifest.read_bytes())["recipe"]["gate_hash"]
    return None


async def run(ctx, source, slots, prepared, arms=ARMS):
    sem = asyncio.Semaphore(4)

    async def one(slot):
        async with sem:
            workflow = EpisodeDiagnosticWorkflow(
                ctx, source, prepared.get(slot.plan_id), arms
            )
            from modules.datagen.pipelines.native.workflow import SlotPlanned

            return await workflow.run(start_event=SlotPlanned(slot=slot))

    watch = asyncio.create_task(halt_watch(ctx))
    try:
        return await asyncio.gather(*(one(slot) for slot in slots))
    finally:
        watch.cancel()
        await asyncio.gather(watch, return_exceptions=True)


def _readonly_plan(recipe, cfg, arms):
    paths = (
        *recipe.config_files,
        *((recipe.frozen_run,) if recipe.frozen_run is not None else ()),
    )
    missing = [str(path) for path in paths if not path.exists()]
    return {
        "pipeline": recipe.pipeline,
        "recipe_type": recipe.recipe_type,
        "review_only": True,
        "comparison": recipe.comparison,
        "cohort": recipe.cohort,
        "arms": arms,
        "source_sha256": source_fingerprint(),
        "configuration_sha256": canonical_hash(cfg),
        "config_files": [str(path) for path in recipe.config_files],
        "frozen_run": str(recipe.frozen_run) if recipe.frozen_run is not None else None,
        "expected_units": recipe.expected_units,
        "missing_inputs": missing,
        "physical_requests": 0,
        "output_mutation": False,
        "runtime_admission": "reviewed NativeRuntimeInputs required before physical requests",
        "budget_usd_cap": str(cfg.budget.usd_cap),
        "training_eligible": False,
    }
