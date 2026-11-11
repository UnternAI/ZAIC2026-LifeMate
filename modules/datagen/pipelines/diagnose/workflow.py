from collections import Counter
import json
from workflows import Workflow, catch_error, step
from workflows.events import StepFailedEvent, StopEvent
import modules.datagen.checks.episode.registry as registry
from modules.datagen.contracts.native import canonical_bytes
from modules.datagen.contracts.episodes.persist import AttemptRow
from modules.datagen.contracts.thinking import PromptVariant, ThinkingTask
from modules.datagen.runtime.episode.adapter import tool_map_from_catalog
from modules.datagen.runtime.episode.backends import Halted, TeacherBackend
from modules.datagen.graphs.native_episode import run_episode
from modules.datagen.runtime.storage.episode_store.db import BudgetExhausted
from modules.datagen.pipelines.native.ladder import (
    DEFERRED,
    SolveResult,
    gate_ctx,
    make_env,
    required_gates,
    solve_ctx,
)
from modules.datagen.pipelines.native.workflow import (
    Authored,
    Blocked,
    SlotPlanned,
    SlotWorkflow,
    Unit,
    Unsent,
)
from modules.datagen.runtime.providers.base import ProviderError
from modules.datagen.runtime.thinking import build_thinking_backend
from modules.datagen.agents.skills import agent_for
from modules.datagen.agents.repair_base import VettingRejected
import modules.datagen.evaluation.completion_ab as completion_ab
from modules.datagen.pipelines.diagnose.configuration import (
    ARMS,
    TUNED_ASSISTED,
    PROFILE_VARIANTS,
    _measure_insight_requests,
)
from modules.datagen.pipelines.diagnose.cohort import eligible_units
from modules.datagen.pipelines.diagnose.scoring import (
    score_effect,
    _completion_condition,
)


class EpisodeDiagnosticWorkflow(Workflow):


    def __init__(self, ctx, source, prepared=None, arms=ARMS):
        super().__init__(timeout=None)
        self.ctx = ctx
        self.source = source
        self.standard = SlotWorkflow(ctx, source)
        self.prepared = prepared
        self.arms = arms

    @catch_error(for_steps=["diagnose"])
    async def failed(self, ev: StepFailedEvent) -> StopEvent:
        if not isinstance(ev.exception, Exception):
            raise ev.exception
        slot = ev.input_event.slot
        snapshot = self.ctx.ledger.slot_snapshot(slot.plan_id)
        fields = snapshot["fields"]
        reason = f"exception:{ev.step_name}:{type(ev.exception).__name__}"
        diagnostic = fields.get("diagnostic_summary") or {
            **fields.get("diagnostic_units", {}),
            "slot": slot.source_ref,
            "group": self.source.group_for(slot),
            "rows": fields.get("diagnostic_rows", []),
            "accounting_unknown": "diagnostic_units" not in fields,
            "blocked": snapshot["disposition"] or reason,
        }
        if snapshot["disposition"] is None:
            diagnostic = {**diagnostic, "blocked": reason}
            self.ctx.ledger.set_slot(
                slot.plan_id, "verifying", diagnostic_summary=diagnostic
            )
            self.ctx.ledger.dispose(slot.plan_id, "blocked_infra", None, (reason,))
        return StopEvent(result=diagnostic)
