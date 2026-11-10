from dataclasses import asdict, dataclass, replace
from pathlib import Path

from lmgen.cases.base import Rejection, load_case, plan_row, put_case
from lmgen.cases.c2_synth import act_twin_cell, issue, register_apps
from lmgen.gates.reference import TAG as REFERENCE_TAG
from lmgen.plan.cells import Cell
from lmgen.roles.writers import DomainCard, WriterCtx, run_author, write_requests
from lmgen.schemas.gen import ConfusableGroupGen, EffectClaimGen, PlannedCallGen, RequestGen, RequestVariantGen, ValueRefGen
from lmgen.world.appspec import AppSpec, Param, ToolSpec

from modules.datagen import intent_lock
from modules.datagen.intent_lock import IntentLock, POLITE_ENDINGS
from modules.datagen.lmgen_curriculum import CurriculumSource, main
from modules.datagen.lmgen_intent_curriculum import IntentCurriculumSource
from modules.datagen.lmgen_workflow_seed import WorkflowSeed, normalize_workflow_blueprint


@dataclass(frozen=True)
class RepairSeed(WorkflowSeed):
    move: str
    archive_update: bool


def cli():
    return main(TargetedRepairSource, source_files=(Path(__file__), Path(intent_lock.__file__),
                                                            Path(__file__).resolve().parents[2] / "lmgen_intent_curriculum.py"))


if __name__ == "__main__":
    raise SystemExit(cli())
