from dataclasses import asdict, replace
from pathlib import Path

from lmgen.asr.base import parse_block, to_spoken
from lmgen.cases.base import Rejection, plan_row, put_case
from lmgen.cases.c2_synth import Authored, act_twin_cell, ask_evidence, ask_twin, evidence_issues, issue
from lmgen.gates import make_result
from lmgen.orchestrate.ladder import gate_ctx
from lmgen.plan.blueprint import execute_blueprint
from lmgen.plan.cells import Cell
from lmgen.roles.writers import WriterCtx, run_author, write_requests

from . import intent_lock
from .intent_lock import IntentLock, POLITE_ENDINGS
from .lmgen_curriculum import CurriculumSource, main


if __name__ == "__main__":
    raise SystemExit(main(IntentCurriculumSource, source_files=(Path(__file__), Path(intent_lock.__file__))))
