import unittest
from pydantic import ValidationError

from modules.datagen.contracts.adaptive import (
    CurriculumArm,
    CurriculumPolicy,
    PolicyComponents,
    PanelStratum,
    ValidationPanel,
)
from modules.datagen.contracts.core import ArtifactRef, canonical_hash
from modules.datagen.evaluation.adaptive import assign_strategy, compare_shadow


class AdaptiveTest(unittest.TestCase):

    def shadow(self, candidate_yield=8, regressions=0, hard_valid=True):
        old = PolicyComponents(
            scheduler=H, lesson_retrieval=H, repair=H, checker=H, budget=H
        )
        new = old.model_copy(update={"scheduler": canonical_hash(b"new")})
        panels = tuple(
            ValidationPanel(
                panel_id=name,
                cohort=cohort,
                strata=(
                    PanelStratum(stratum="all", attempted=30, valid_nonredundant=count),
                ),
                case_hashes=tuple(
                    canonical_hash(f"{cohort}-{i}".encode()) for i in range(30)
                ),
                strategy_hash=canonical_hash(new if name == "candidate" else old),
                checker_hash=H,
                budget_hash=H,
                hard_valid=hard_valid,
                attempted=30,
                valid_nonredundant=count,
                regressions=regressions if name == "candidate" else 0,
                evidence_refs=(REF,),
            )
            for cohort in ("stable", "fresh")
            for name, count in (
                ("static", 5),
                ("random", 6),
                ("candidate", candidate_yield),
            )
        )
        return dict(
            receipt_id="r",
            previous=old,
            proposed=new,
            selection_case_hashes=(),
            panels=panels,
            verify_panel=lambda p: p in panels,
        )

    def test_shadow_proxy_gain_and_rollback(self):
        receipt = compare_shadow(**self.shadow())
        self.assertEqual(receipt.decision, "promote")
        self.assertEqual(receipt.student_effect, "unmeasured")
        for args in (
            self.shadow(5),
            self.shadow(regressions=1),
            self.shadow(hard_valid=False),
        ):
            result = compare_shadow(**args)
            self.assertEqual(result.decision, "rollback")
            self.assertEqual(
                result.active_strategy_hash, canonical_hash(result.previous)
            )


    def test_shadow_fails_closed_without_owner_or_replication(self):
        args = self.shadow()
        args.pop("verify_panel")
        self.assertIn("unverified_panel_owner", compare_shadow(**args).reasons)
        args = self.shadow()
        args["panels"] = args["panels"][:3]
        self.assertIn("insufficient_independent_panels", compare_shadow(**args).reasons)

    def test_shadow_per_stratum_regression_blocks_aggregate_gain(self):
        args = self.shadow()
        panels = []
        for panel in args["panels"]:
            first = 0 if panel.panel_id == "candidate" else 1
            panels.append(
                panel.model_copy(
                    update={
                        "strata": (
                            PanelStratum(
                                stratum="ask", attempted=10, valid_nonredundant=first
                            ),
                            PanelStratum(
                                stratum="act",
                                attempted=20,
                                valid_nonredundant=panel.valid_nonredundant - first,
                            ),
                        )
                    }
                )
            )
        args["panels"] = tuple(panels)
        args["verify_panel"] = lambda p: p in panels
        receipt = compare_shadow(**args)
        self.assertEqual(receipt.decision, "rollback")
        self.assertIn("stratum_regression", receipt.reasons)

    def test_scheduler_rejects_unverified_observed_yield(self):
        arm = CurriculumArm(
            arm_id="a",
            attempts=2,
            quality_passes=2,
            audited_valid_nonredundant=2,
            audit_refs=(REF,),
            difficulty=0.5,
            novelty=0.5,
        )
        with self.assertRaises(ValueError):
            assign_strategy(
                assignment_id="forged",
                policy=CurriculumPolicy(version="1", mode="adaptive"),
                arms=(arm,),
                slots=("s",),
                seed=1,
            )
