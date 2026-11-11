import copy
import importlib.util
import json
from pathlib import Path
import unittest
from modules.datagen.contracts.core import CaseRecord
from modules.datagen.contracts.core import DecisionGen
from modules.datagen.contracts.core import ToolCall
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.runtime.execution import Runtime
from modules.datagen.runtime.execution import ResultProjection
from tests.datagen.test_gates import GateFixture
from tests.datagen.test_gates import InventedSession

try:
    import modules.datagen.runtime.rendering.renderer as render
    import modules.datagen.checks.student as student
except ImportError:
    render = student = None


class FixtureTokenizer:
    chat_template = "invented-qwen-shaped-test-template"

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


class RenderStudentTests(unittest.TestCase):


    def test_terminal_reply_missing_and_partial_or_altered_trace_rejected(self):
        attempt = self.episode(reply="")
        with self.assertRaises(render.RenderError):
            render.render_attempt(attempt, self.pin)
        with self.assertRaises(render.RenderError):
            render.render_attempt(
                attempt.model_copy(update={"decisions": attempt.decisions[:-1]}),
                self.pin,
            )

    def test_empty_reasoning_masks_and_context_cap_are_verified(self):
        attempt = self.episode(reasoning="")
        rows = render.render_attempt(attempt, self.pin)
        self.assertEqual([s[1] for s in rows[0].segments], [0, 0, 1])
        damaged = rows[0].model_copy(
            update={"segments": ((rows[0].prompt, 1), (rows[0].target, 1))}
        )
        with self.assertRaises(render.RenderError):
            render.validate_row(damaged, self.pin)
        tiny = render.RendererPin(
            ledger=self.db,
            tokenizer=FixtureTokenizer(),
            test_only=True,
            max_context=100,
        )
        with self.assertRaises(render.RenderError):
            render.render_attempt(attempt, tiny)


    def test_projection_lossless_guard_distinguishes_bool_int_float(self):
        for value in [1, 1.0]:
            rt = Runtime(
                lambda c, *a, **k: InventedSession(c),
                self.db,
                observation_projector=lambda call, raw: ResultProjection(
                    result={**raw, "ok": value}, renderer_hash="a" * 64
                ),
            )
            live = rt.start_attempt(self.case, "guard-" + str(value))
            obs = rt.step(
                live,
                DecisionGen(
                    kind="act",
                    reasoning="",
                    call=ToolCall(name="orbital.peek", arguments={}),
                ),
            )
            self.assertIsNotNone(obs.infrastructure_error)

    def test_live_proof_never_accepts_fake_tokenizer(self):
        attempt = self.episode()
        proof = render.RenderProofPort(self.pin).verify(
            self.case, attempt, self.f.criteria, self.db
        )
        self.assertEqual(proof.status, "unknown")

    def test_all_three_modes_bound_per_step_and_reasoning_or_base_can_qualify(self):
        rows = render.render_attempt(self.episode(), self.pin)
        binding = student.bind_rows(
            rows, self.pin, student_model_hash="b" * 64, base_model_hash="c" * 64
        )
        outputs = []
        for row in rows:
            for mode in student.MODES:
                expected = student.expected_run(row, binding, mode)
                body = row.action if mode != "student_no_prefix" else row.target
                outputs.append(
                    student.RawStudentOutput(
                        **expected,
                        raw_output=self.db.put_artifact(body.encode()),
                        dispatched=True,
                        response_complete=True,
                        delivery="response_captured",
                        termination="stop",
                    )
                )
        report = student.check_student(rows, outputs, binding)
        self.assertTrue(report.student_compatible)
        self.assertFalse(report.live_certified)
        self.assertEqual(len(report.receipts), 9)
        self.assertTrue(
            all(
                not r.eligible for r in report.receipts if r.mode == "student_no_prefix"
            )
        )
        wrong = [o.model_copy(update={"model_hash": "d" * 64}) for o in outputs]
        self.assertFalse(student.check_student(rows, wrong, binding).student_compatible)
        self.assertFalse(
            student.check_student(rows, outputs[:-1], binding).student_compatible
        )

    def outputs(self, rows, binding):
        return [
            student.RawStudentOutput(
                **student.expected_run(r, binding, mode),
                raw_output=self.db.put_artifact(
                    (r.target if mode == "student_no_prefix" else r.action).encode()
                ),
                dispatched=True,
                response_complete=True,
                delivery="response_captured",
                termination="stop",
            )
            for r in rows
            for mode in student.MODES
        ]

    def test_self_consistent_manifest_mutations_cannot_change_exact_row_bindings(self):
        from dataclasses import replace
        from modules.datagen.runtime.rendering.renderer import (
            canonical_bytes as exact_bytes,
        )

        rows = render.render_attempt(self.episode(), self.pin)

        class ObserveCapture:
            def __init__(self):
                self.calls = []

            def verify(self, output, expected, ledger):
                self.calls.append(expected)
                return True

        verifier = ObserveCapture()
        binding = student.bind_rows(
            rows,
            self.pin,
            student_model_hash="b" * 64,
            base_model_hash="c" * 64,
            capture_verifier=verifier,
        )
        positive = student.check_student(rows, self.outputs(rows, binding), binding)
        self.assertTrue(positive.student_compatible)
        self.assertEqual(len(verifier.calls), len(rows) * 3)
        mutations = [
            (
                "member_" + field,
                lambda data, field=field: data.model_copy(
                    update={
                        "rows": tuple(
                            member.model_copy(update={field: "d" * 64})
                            for member in data.rows
                        )
                    }
                ),
            )
            for field in (
                "target_hash",
                "renderer_hash",
                "reasoning_prefix_hash",
                "diagnostic_prefix_hash",
            )
        ]
        mutations += [
            (
                "top_" + field,
                lambda data, field=field: data.model_copy(update={field: "e" * 64}),
            )
            for field in ("renderer_hash", "tokenizer_hash")
        ]
        mutations += [
            (
                "diagnostic_mode_policy",
                lambda data: data.model_copy(update={"diagnostic_forced_close": True}),
            )
        ]
        for name, mutate in mutations:
            with self.subTest(name=name):
                verifier.calls = []
                changed = mutate(binding.data)
                forged = replace(
                    binding,
                    data=changed,
                    evidence_ref=self.db.put_artifact(exact_bytes(changed)),
                )
                outputs = self.outputs(rows, forged)
                report = student.check_student(rows, outputs, forged)
                self.assertFalse(report.student_compatible, name)
                self.assertFalse(report.live_certified, name)
                self.assertFalse(
                    any(receipt.eligible for receipt in report.receipts), name
                )
                self.assertEqual(verifier.calls, [], name)


    def test_live_student_certification_requires_authoritative_transport_capture_port(
        self,
    ):
        rows = render.render_attempt(self.episode(), self.pin)
        binding = student.bind_rows(
            rows, self.pin, student_model_hash="b" * 64, base_model_hash="c" * 64
        )
        from unittest.mock import patch

        with patch.object(
            render.RendererPin, "certifying", new=property(lambda self: True)
        ):
            self.assertFalse(
                student.check_student(
                    rows, self.outputs(rows, binding), binding
                ).live_certified
            )


    def test_render_proof_checks_native_action_grammar_and_typed_equality(self):
        attempt = self.episode()
        from unittest.mock import patch

        class BrokenTokenizer(FixtureTokenizer):
            def apply_chat_template(self, *args, **kwargs):
                return (
                    super()
                    .apply_chat_template(*args, **kwargs)
                    .replace("</function>", "<malformed/>")
                )

        broken = render.RendererPin(
            ledger=self.db, tokenizer=BrokenTokenizer(), test_only=True
        )


        with (
            patch.object(
                render.RendererPin, "certifying", new=property(lambda self: True)
            ),
            patch.object(
                self.pin.tokenizer,
                "apply_chat_template",
                new=broken.tokenizer.apply_chat_template,
            ),
        ):
            proof = render.RenderProofPort(self.pin).verify(
                self.case, attempt, self.f.criteria, self.db
            )
            self.assertEqual(proof.status, "unknown")


if __name__ == "__main__":
    unittest.main()
