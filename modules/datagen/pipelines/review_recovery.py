from pathlib import Path

from workflows import Workflow, step
from workflows.events import Event, StartEvent, StopEvent

from modules.datagen.contracts.adjudication import AdjudicationInput, AdjudicationResult
from modules.datagen.contracts.core import (
    AuditRecord,
    GateResult,
    canonical_bytes,
    canonical_hash,
)
from modules.datagen.graphs.review_adjudication import build_review_adjudication_graph


def recovery_checker_hash():
    root = Path(__file__).parents[1]
    return canonical_hash(
        {
            path: canonical_hash((root / path).read_bytes())
            for path in (
                "contracts/adjudication.py",
                "graphs/review_adjudication.py",
                "pipelines/review_recovery.py",
            )
        }
    )


class RecoveredReview(Event):
    value: AdjudicationInput
    result: AdjudicationResult


class ReviewRecoveryWorkflow(Workflow):


    def __init__(self, *, ledger, ports, checkpointer):
        super().__init__(timeout=None)
        self.ledger = ledger
        self.checker_hash = recovery_checker_hash()
        self.graph = build_review_adjudication_graph(ports, checkpointer=checkpointer)


    @step
    async def persist(self, ev: RecoveredReview) -> StopEvent:
        ref = self.ledger.put_artifact(canonical_bytes(ev.result))
        self.ledger.record_evidence(
            AuditRecord(
                audit_run_id="review-recovery:"
                + canonical_hash((self.checker_hash, ev.result.input_hash)),
                case_hash=ev.result.candidate_hash,
                attempt_id=ev.value.public_request.attempt_id,
                recipe_hash=self.ledger.plan.recipe.digest(),
                gates=(
                    GateResult(
                        name="REVIEW_RECOVERY_DIAGNOSTIC",
                        status="unknown",
                        reason_codes=("full_gate_recheck_required",),
                        input_hash=ev.result.input_hash,
                        checker_hash=self.checker_hash,
                        criteria_hash=canonical_hash(
                            ev.value.original.required_criteria
                        ),
                        evidence_refs=(ref,),
                    ),
                ),
            )
        )
        return StopEvent(
            result={
                "result": ev.result,
                "receipt": ref,
                "release_eligible": False,
                "dataset_rows_written": 0,
            }
        )
