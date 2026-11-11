import asyncio

from langgraph.checkpoint.memory import InMemorySaver

from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.pipelines.review_recovery import ReviewRecoveryWorkflow
from modules.datagen.runtime.storage.ledger import Ledger
from tests.datagen.test_ledger import plan, prices
from tests.datagen.test_review_adjudication import Ports, value


def test_recovery_is_persisted_once_and_reopen_does_not_review_again(tmp_path):
    async def execute():
        ports, saver, item = Ports(), InMemorySaver(), value()
        with Ledger(
            tmp_path / "run",
            plan(),
            pricing=prices(),
        ) as ledger:
            first = await ReviewRecoveryWorkflow(
                ledger=ledger, ports=ports, checkpointer=saver
            ).run(value=item)
            second = await ReviewRecoveryWorkflow(
                ledger=ledger, ports=ports, checkpointer=saver
            ).run(value=item)
            assert first["result"].outcome == "rescue_candidate"
            assert first["receipt"] == second["receipt"]
            assert ledger.read_artifact(first["receipt"]) == canonical_bytes(
                first["result"]
            )
            assert len(ports.requests) == 1
            assert len(ledger.records("audit")) == 1
            assert ledger.records("audit")[0].gates[0].status == "unknown"
            assert not ledger.records("release") and not ledger.records("disposition")
            assert first["dataset_rows_written"] == 0 and not first["release_eligible"]

    asyncio.run(execute())


def test_recipe_run_profile_and_reviewer_change_cannot_reuse_prior_rescue(tmp_path):

    asyncio.run(execute())
