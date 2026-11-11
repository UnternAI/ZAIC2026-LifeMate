import json
from dataclasses import asdict
from dataclasses import replace

from modules.datagen.sources.base import Rejection
from modules.datagen.sources.base import load_case
from modules.datagen.sources.base import plan_row
from modules.datagen.sources.base import put_case
from modules.datagen.sources.synthetic.apps import _atomic_write
from modules.datagen.sources.synthetic.apps import act_twin_cell
from modules.datagen.sources.synthetic.apps import issue
from modules.datagen.sources.synthetic.apps import register_apps
from modules.datagen.sources.curriculum.cells import Cell
from modules.datagen.agents.native.writers import DomainCard
from modules.datagen.agents.native.writers import WriterCtx
from modules.datagen.agents.native.writers import run_author
from modules.datagen.agents.native.writers import write_requests
from modules.datagen.contracts.episodes.gen import BlueprintGen
from modules.datagen.contracts.episodes.gen import ConfusableGroupGen
from modules.datagen.contracts.episodes.gen import EffectClaimGen
from modules.datagen.contracts.episodes.gen import PlannedCallGen
from modules.datagen.contracts.episodes.gen import RequestGen
from modules.datagen.contracts.episodes.gen import RequestVariantGen
from modules.datagen.contracts.episodes.gen import ValueRefGen
from modules.datagen.contracts.episodes.gen import WorldGen
from modules.datagen.world.appspec import AppSpec
from modules.datagen.world.appspec import Collection
from modules.datagen.world.appspec import FieldSpec
from modules.datagen.world.appspec import Param
from modules.datagen.world.appspec import ToolSpec

from modules.datagen.contracts.intent import IntentLock
from modules.datagen.sources.curriculum.intent import IntentCurriculumSource
from modules.datagen.sources.curriculum.seed import normalize_workflow_blueprint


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
            raise ValueError(
                f"incomplete preflight coverage in {group}: missing={sorted(expected - actual)}, "
                f"extra={sorted(actual - expected)}"
            )
        if group == "conditional_effect":
            utterances = [u.case.public.utterance for u in units]
            if (
                len({u.audio_text for u in utterances}) != 1
                or not utterances[0].block
                or len({u.block for u in utterances}) != 1
            ):
                raise ValueError(
                    "conditional effect requires identical clean text and ASR blocks"
                )
