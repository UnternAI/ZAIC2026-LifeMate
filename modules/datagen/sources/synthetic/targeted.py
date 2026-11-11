from dataclasses import asdict; from dataclasses import dataclass; from dataclasses import replace
from pathlib import Path
import inspect

from modules.datagen.sources.base import Rejection; from modules.datagen.sources.base import load_case; from modules.datagen.sources.base import plan_row; from modules.datagen.sources.base import put_case
from modules.datagen.sources.synthetic.apps import act_twin_cell; from modules.datagen.sources.synthetic.apps import issue; from modules.datagen.sources.synthetic.apps import register_apps
from modules.datagen.checks.episode.reference import TAG as REFERENCE_TAG
from modules.datagen.sources.curriculum.cells import Cell
from modules.datagen.agents.native.writers import DomainCard; from modules.datagen.agents.native.writers import WriterCtx; from modules.datagen.agents.native.writers import run_author; from modules.datagen.agents.native.writers import write_requests
from modules.datagen.contracts.episodes.gen import ConfusableGroupGen; from modules.datagen.contracts.episodes.gen import EffectClaimGen; from modules.datagen.contracts.episodes.gen import PlannedCallGen; from modules.datagen.contracts.episodes.gen import RequestGen; from modules.datagen.contracts.episodes.gen import RequestVariantGen; from modules.datagen.contracts.episodes.gen import ValueRefGen
from modules.datagen.world.appspec import AppSpec; from modules.datagen.world.appspec import Param; from modules.datagen.world.appspec import ToolSpec

import modules.datagen.contracts.intent as intent_lock
from modules.datagen.contracts.intent import IntentLock; from modules.datagen.contracts.intent import POLITE_ENDINGS
from modules.datagen.sources.curriculum.completion import CurriculumSource; from modules.datagen.sources.curriculum.completion import main
from modules.datagen.sources.curriculum.intent import IntentCurriculumSource
from modules.datagen.sources.curriculum.seed import WorkflowSeed; from modules.datagen.sources.curriculum.seed import normalize_workflow_blueprint


@dataclass(frozen=True)
class RepairSeed(WorkflowSeed):
    move: str
    archive_update: bool


def cli():
    return main(TargetedRepairSource, source_files=(Path(__file__), Path(intent_lock.__file__),
                                                  Path(inspect.getfile(IntentCurriculumSource))))
