import json
from pathlib import Path
import subprocess
import sys
import ast
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class CLITests(unittest.TestCase):


    def test_public_entrypoint_has_five_commands_and_only_the_existing_packet_utility(self):
        result = subprocess.run(
            [sys.executable, "-m", "modules.datagen", "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in ("prepare", "plan", "run", "audit", "export"):
            self.assertIn(command, result.stdout)
        guards = []
        for path in (ROOT / "modules/datagen").rglob("*.py"):
            tree = ast.parse(path.read_text())
            for node in tree.body:
                if (
                    isinstance(node, ast.If)
                    and "__name__" in ast.unparse(node.test)
                    and "__main__" in ast.unparse(node.test)
                ):
                    guards.append(path.relative_to(ROOT / "modules/datagen").as_posix())
        self.assertEqual(sorted(guards), ["__main__.py", "authored_batch.py", "authored_flow/__main__.py", "sources/trainfmt_packet.py"])

    def test_trusted_supported_composition_uses_actual_workflow_sdk_and_ledger(self):
        import asyncio
        from modules.datagen.pipelines.bootstrap import run_supported
        from modules.datagen.pipelines.episodes import GenerationWorkflow
        from modules.datagen.runtime.rendering.renderer import RendererPin
        from tests.datagen.test_render_student import FixtureTokenizer
        from tests.datagen.test_graphs import GraphTests

        f = GraphTests(methodName="runTest")
        f.setUp()
        self.addCleanup(f.doCleanups)
        pin = RendererPin(ledger=f.db, tokenizer=FixtureTokenizer(), test_only=True)
        workflow = GenerationWorkflow(
            ports=f.ports, limits=f.limits, cases={f.case.slot_id: f.case}
        )
        report = asyncio.run(
            run_supported(
                workflow=workflow,
                plan=f.plan,
                cases={f.case.slot_id: f.case},
                renderer_pin=pin,
            )
        )
        self.assertEqual(report.blocked_infra, 1)
        self.assertGreater(len(f.wires), 0)
        self.assertEqual(len(f.db.records("attempt")), 1)
        self.assertEqual(f.db.records("release"), ())
        self.assertFalse(report.slots[0].released)
        self.assertIn("DispositionWritten", report.events)
