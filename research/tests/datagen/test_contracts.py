import json
import unittest
from typing import Literal

from pydantic import Field
from pydantic import ValidationError

from modules.datagen.contracts.core import AgentCallRecord
from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import AuditRecord
from modules.datagen.contracts.core import CaseDraftGen
from modules.datagen.contracts.core import DecisionGen
from modules.datagen.contracts.core import DispositionRecord
from modules.datagen.contracts.core import GateResult
from modules.datagen.contracts.core import RecipeIdentity
from modules.datagen.contracts.core import VisiblePacket
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.contracts.core import parse_record
from modules.datagen.contracts.core import provider_schema
from modules.datagen.contracts.core import render_example
from modules.datagen.contracts.core import render_field_spec


class ContractTests(unittest.TestCase):


    def test_pass_requires_actual_evidence_and_nonempty_reason(self):
        with self.assertRaises(ValidationError):
            GateResult(
                name="SOURCE",
                status="pass",
                reason_codes=("OK",),
                input_hash="c" * 64,
                checker_hash="d" * 64,
                criteria_hash="e" * 64,
                evidence_refs=(),
            )


class ReservationBudgetContractTests(unittest.TestCase):
    def test_total_token_budget_requires_explicit_input_and_output_bounds(self):
        from modules.datagen.contracts.core import DispatchReceipt

        fields = dict(
            dispatch_id="d",
            logical_key="l",
            attempt_id="a",
            recipe_hash="a" * 64,
            request_hash="b" * 64,
            output_schema_hash="c" * 64,
            model="invented",
            delivery="reserved",
            reserved_tokens=100,
            reserved_cost_usd="1",
            evidence_refs=(),
        )
        with self.assertRaises(ValidationError):
            DispatchReceipt(**fields)
        with self.assertRaises(ValidationError):
            DispatchReceipt(
                **fields, reserved_input_tokens=40, reserved_output_tokens=100
            )
        valid = DispatchReceipt(
            **fields, reserved_input_tokens=40, reserved_output_tokens=60
        )
        self.assertEqual(
            valid.reserved_tokens,
            valid.reserved_input_tokens + valid.reserved_output_tokens,
        )


if __name__ == "__main__":
    unittest.main()
