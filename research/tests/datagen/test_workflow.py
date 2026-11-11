import asyncio
from pathlib import Path
import unittest
from modules.datagen.runtime.storage.ledger import Ledger
from modules.datagen.contracts.core import DispositionRecord
from modules.datagen.contracts.core import canonical_hash
import tests.datagen.test_graphs as graph_fixture

try:
    import modules.datagen.pipelines.episodes as workflow
except ImportError:
    workflow = None


class WorkflowTests(unittest.TestCase):

    def build(self, cases=None):
        f = self.f
        return workflow.GenerationWorkflow(
            ports=f.ports, limits=f.limits, cases=cases or {f.case.slot_id: f.case}
        )


    def test_cancellation_reconciles_started_calls_without_resend(self):
        async def scenario():
            f = self.f
            entered = asyncio.Event()
            original = f.ports.agent_factory

            def factory(role, identity):
                agent = original(role, identity)

                class Waiting:
                    async def run(self, packet, output_type):
                        result = await agent.run(packet, output_type)
                        if role == "solver":
                            entered.set()
                            await asyncio.Event().wait()
                        return result

                return Waiting()

            from dataclasses import replace

            w = workflow.GenerationWorkflow(
                ports=replace(f.ports, agent_factory=factory),
                limits=f.limits,
                cases={"slot": f.case},
            )
            task = asyncio.create_task(w.run(f.plan))
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(
                f.db.latest_dispositions()["slot"].disposition, "blocked_infra"
            )
            count = len(f.wires)
            await self.build().run(f.plan)
            self.assertEqual(len(f.wires), count)

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
