from contextlib import contextmanager
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import modules.datagen.runtime.rendering.renderer as render
import modules.datagen.checks.student as student
from modules.datagen.contracts.core import CaseRecord
from modules.datagen.contracts.core import DecisionGen
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.runtime.execution import Runtime
from tests.datagen.test_gates import GateFixture
from tests.datagen.test_gates import InventedSession
from tests.datagen.test_render_student import FixtureTokenizer


class SchemaDialectTests(unittest.TestCase):
    def parsed(self, value, schema):
        return (
            student.parse_action(action({"value": value}), catalog({"value": schema}))
            .calls[0]
            .arguments["value"]
        )

    def reject(self, value, schema, code):
        with self.assertRaises(student.CompatibilityError) as caught:
            self.parsed(value, schema)
        self.assertEqual(getattr(caught.exception, "code", None), code)


class ParserIdentityTests(unittest.TestCase):
    def setUp(self):
        f = GateFixture(methodName="runTest")
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.f = f
        self.db = f.db
        self.pin = render.RendererPin(
            ledger=self.db, tokenizer=FixtureTokenizer(), test_only=True
        )


    def outputs(self, rows, binding):
        return [
            student.RawStudentOutput(
                **student.expected_run(row, binding, mode),
                raw_output=self.db.put_artifact(
                    (row.target if mode == "student_no_prefix" else row.action).encode()
                ),
                dispatched=True,
                response_complete=True,
                delivery="response_captured",
                termination="stop",
            )
            for row in rows
            for mode in student.MODES
        ]

    def test_both_parser_source_files_invalidate_renderer_without_text_change(self):
        _, attempt = self.terminal_episode()
        before = render.render_attempt(attempt, self.pin)
        for filename in ("student.py", "schema_dialect.py"):
            with changed_source(filename):
                after = render.render_attempt(attempt, self.pin)
                self.assertEqual(before[0].prompt, after[0].prompt)
                self.assertEqual(before[0].target, after[0].target)
                self.assertNotEqual(before[0].renderer_hash, after[0].renderer_hash)
                self.assertNotEqual(before[0].row_hash, after[0].row_hash)
        self.assertFalse(self.pin.certifying)

    def test_standalone_checker_rejects_stale_rows_artifacts_and_outputs(self):
        _, attempt = self.terminal_episode()
        rows = render.render_attempt(attempt, self.pin)
        binding = student.bind_rows(
            rows, self.pin, student_model_hash="b" * 64, base_model_hash="c" * 64
        )
        outputs = self.outputs(rows, binding)
        self.assertTrue(
            student.check_student(rows, outputs, binding).student_compatible
        )
        for filename in ("student.py", "schema_dialect.py"):
            with changed_source(filename):
                report = student.check_student(rows, outputs, binding)
                self.assertFalse(report.student_compatible)
                self.assertFalse(report.live_certified)
                self.assertIn("binding_or_render_invalid", report.reason_codes)
                fresh = render.render_attempt(attempt, self.pin)
                self.assertFalse(
                    student.check_student(fresh, outputs, binding).student_compatible
                )
                current = student.bind_rows(
                    fresh,
                    self.pin,
                    student_model_hash="b" * 64,
                    base_model_hash="c" * 64,
                )
                self.assertNotEqual(
                    student.expected_run(rows[0], binding, "student_reasoning")[
                        "run_id"
                    ],
                    student.expected_run(fresh[0], current, "student_reasoning")[
                        "run_id"
                    ],
                )
                self.assertFalse(
                    student.check_student(fresh, outputs, current).student_compatible
                )
                stale_artifact = replace(current, evidence_ref=binding.evidence_ref)
                self.assertFalse(
                    student.check_student(
                        fresh, self.outputs(fresh, current), stale_artifact
                    ).student_compatible
                )
        with self.assertRaises(AttributeError):
            student.check_student(rows, outputs, replace(binding, pin=None))
