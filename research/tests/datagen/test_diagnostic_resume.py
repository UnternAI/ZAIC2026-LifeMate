import asyncio
from decimal import Decimal
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
from unittest.mock import patch

import pytest

from modules.datagen.contracts.diagnostic import DiagnosticRecipe
from modules.datagen.contracts.episodes.persist import AttemptRow, PlanRowRecord
from modules.datagen.contracts.native import ArtifactRef
from modules.datagen.pipelines.diagnose.configuration import (
    comparison_arms,
    diagnostic_identity,
    diagnostic_run_name,
)
from modules.datagen.pipelines.diagnose.runner import durable_results, source_gate_hash
from modules.datagen.pipelines.diagnose.runner import shadow_review
from modules.datagen.pipelines.diagnose.workflow import EpisodeDiagnosticWorkflow
from modules.datagen.pipelines.native.workflow import (
    Authored,
    Preflighted,
    SlotPlanned,
    Unit,
)
from modules.datagen.runtime.configuration import RecipeIdentity
from modules.datagen.runtime.storage.episode_store.db import EpisodeJournal, LedgerError

H = "a" * 64


def journal(tmp_path):
    recipe = RecipeIdentity(
        **{
            key: H
            for key in (
                "config_hash",
                "code_hash",
                "vendor_pins_hash",
                "tokenizer_hash",
                "zaic_tools_hash",
                "renderer_hash",
                "gate_hash",
                "exclusions_hash",
                "denylist_hash",
            )
        },
        seed=1,
        served_models={},
    )
    return EpisodeJournal(
        tmp_path / "journal.sqlite", recipe, create=True, usd_cap=Decimal("1")
    )


def test_workflow_framework_catches_one_failed_author_without_model_calls(tmp_path):
    with journal(tmp_path) as db:
        plan = slot()
        db.plan([plan])
        source = NS(
            group_for=lambda slot: "invented",
            author=AsyncMock(side_effect=ValueError("invented")),
        )
        ctx = NS(ledger=db, check_halts=lambda: False)
        workflow = EpisodeDiagnosticWorkflow(ctx, source, arms=("baseline",))

        async def execute():
            return await workflow.run(start_event=SlotPlanned(slot=plan))

        result = asyncio.run(execute())
        assert result["blocked"] == "exception:diagnose:ValueError"
        assert result["accounting_unknown"] is True
        assert db.slot_snapshot(plan.plan_id)["disposition"] == "blocked_infra"
