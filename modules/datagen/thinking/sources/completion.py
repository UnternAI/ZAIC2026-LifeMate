import json
from dataclasses import asdict, replace

from lmgen.cases.base import Rejection, load_case, plan_row, put_case
from lmgen.cases.c2_synth import _atomic_write, act_twin_cell, issue, register_apps
from lmgen.plan.cells import Cell
from lmgen.roles.writers import DomainCard, WriterCtx, run_author, write_requests
from lmgen.schemas.gen import (
    BlueprintGen, ConfusableGroupGen, EffectClaimGen, PlannedCallGen, RequestGen, RequestVariantGen, ValueRefGen, WorldGen,
)
from lmgen.world.appspec import AppSpec, Collection, FieldSpec, Param, ToolSpec

from modules.datagen.intent_lock import IntentLock
from modules.datagen.lmgen_intent_curriculum import IntentCurriculumSource
from modules.datagen.lmgen_workflow_seed import normalize_workflow_blueprint


class CompletionBoundarySource(IntentCurriculumSource):


    def __init__(self, cfg, *, fixture_writer=False):
        super().__init__(cfg, (CARD,))
        self.fixture_writer = fixture_writer

    @staticmethod
    def _seed(family):
        return CompletionSeed()


    def validate_preflight(self, slot, units):
        group = self.group_for(slot)
        expected = {
            (f"lmgen-c2-{slot.plan_id}-{role}0", track, cell.behaviour)
            for role, cell in zip(("v", "t"), CELLS[group])
            for track in ("text", "asr")
        }
        actual = {(u.case.case_id, u.track, u.case.gold.behaviour) for u in units}
        if actual != expected or len(units) != len(expected):
            raise ValueError(f"incomplete preflight coverage in {group}: missing={sorted(expected - actual)}, "
                             f"extra={sorted(actual - expected)}")
        if group == "conditional_effect":
            utterances = [u.case.public.utterance for u in units]
            if (len({u.audio_text for u in utterances}) != 1 or not utterances[0].block
                    or len({u.block for u in utterances}) != 1):
                raise ValueError("conditional effect requires identical clean text and ASR blocks")
