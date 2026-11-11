from datetime import datetime
from datetime import timezone
from decimal import Decimal
import importlib
import importlib.util
import json
import unittest

from pydantic import ValidationError
from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash

H = "a" * 64
NOW = datetime(2026, 11, 8, tzinfo=timezone.utc)


def registry():
    p = importlib.import_module("modules.datagen.runtime.profiles")
    teacher = p.RoleModelProfile(**profile_values())
    student = p.RoleModelProfile(**profile_values(True))
    return p.RoleModelRegistry(
        schema_version="2",
        profiles=(teacher, student),
        assignments=tuple(
            p.RoleAssignment(role=role, profile_id=profile.profile_id)
            for profile in (teacher, student)
            for role in profile.permitted_roles
        ),
    )


class ProfileTests(unittest.TestCase):


    def test_local_qwen_cannot_be_teacher(self):
        for role in (
            "author",
            "solver",
            "semantic_reviewer",
            "causal_reviewer",
            "feedback",
        ):
            values = profile_values(True)
            values["permitted_roles"] = (role,)
            with self.subTest(role=role), self.assertRaises(ValidationError):
                self.p.RoleModelProfile(**values)


    def test_parameter_limit_and_tariff_semantics_are_bound(self):
        for change in (
            "policy",
            "input",
            "output",
            "tariff_kind",
            "zero_rate",
            "negative_rate",
        ):
            data = profile_values(True)
            if change == "policy":
                data["parameters"] = data["parameters"].model_copy(
                    update={"max_output_tokens": 129}
                )
            if change == "input":
                data["input_capacity"] = 4097
            if change == "output":
                data["max_output_tokens"] = 1025
            if change in ("tariff_kind", "zero_rate", "negative_rate"):
                tariff = data["tariff"].model_dump()
                if change == "tariff_kind":
                    tariff["accounting_kind"] = "provider_invoice"
                else:
                    tariff["input_per_token"] = Decimal(
                        "0" if change == "zero_rate" else "-1"
                    )
                data["tariff"] = tariff
            with self.subTest(change=change), self.assertRaises(ValidationError):
                self.p.RoleModelProfile(**data)


    def test_evidence_dates_are_aware_ordered_and_not_self_certifying(self):
        data = profile_values()["capability"].model_dump()
        for field, value in [
            ("observed_at", datetime(2026, 11, 8)),
            ("expires_at", NOW),
            ("verifier_id", "arbitrary.import:callable"),
            ("source_refs", ()),
        ]:
            changed = {**data, field: value}
            with self.subTest(field=field), self.assertRaises(ValidationError):
                self.p.CapabilityEvidence.model_validate(changed)

        self.assertEqual(
            self.p.CapabilityEvidence.model_validate(data).evidence_id, "capability"
        )
        self.assertFalse(
            hasattr(self.p.CapabilityEvidence.model_validate(data), "certified")
        )

    def test_frozen_extra_forbidden_and_registered_parameter_modes(self):
        profile = self.p.RoleModelProfile(**profile_values(True))
        with self.assertRaises(ValidationError):
            profile.profile_id = "replacement"
        with self.assertRaises(ValidationError):
            self.p.RoleModelProfile(**{**profile_values(True), "certified": True})
        for field, value in [
            ("n", 2),
            ("echo", True),
            ("stream", True),
            ("temperature", Decimal("1")),
            ("seed", 1),
            ("schema_mode", "json_schema"),
            ("thinking", "enabled"),
        ]:
            data = profile_values(True)
            policy = data["parameters"].model_dump()
            policy[field] = value
            data["parameters"] = policy

            try:
                policy_hash = self.p.ParameterPolicy.model_validate(policy).digest()
            except ValidationError:
                policy_hash = H
            data["capability"] = {
                **data["capability"].model_dump(),
                "parameter_policy_hash": policy_hash,
            }
            with self.subTest(field=field), self.assertRaises(ValidationError):
                self.p.RoleModelProfile(**data)


if __name__ == "__main__":
    unittest.main()
