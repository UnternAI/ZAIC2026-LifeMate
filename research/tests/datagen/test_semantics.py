import asyncio
from modules.datagen.contracts.core import SemanticVerdictGen
from modules.datagen.contracts.core import canonical_hash
from tests.datagen.test_gates import GateFixture
from tests.datagen.test_gates import decision
from tests.datagen.test_gates import gates


class SemanticTests(GateFixture):

    def test_real_sdk_captured_independent_reviews_pass_and_do_not_grant_release(self):
        a = self.solve()
        semantic, causal = self.reviews(a)
        results = self.evaluate(a, semantic=tuple(semantic), causal=tuple(causal))
        self.assertEqual(results["CASE_SEMANTICS"].status, "pass")
        self.assertEqual(results["REASONING_CAUSAL"].status, "pass")
        self.assertFalse(
            gates.episode_verified(list(results.values()), gates.REQUIRED_GATES)
        )

    def test_reviewer_disagreement_is_unknown_and_semantic_cannot_substitute_causal(
        self,
    ):
        a = self.solve()
        semantic, causal = self.reviews(a)
        results = self.evaluate(a, semantic=tuple(semantic), causal=())
        self.assertEqual(results["REASONING_CAUSAL"].status, "unknown")
        changed = semantic[0].model_copy(update={"turn_index": 0})
        self.assertNotEqual(
            self.evaluate(a, semantic=(changed, semantic[1]), causal=tuple(causal))[
                "CASE_SEMANTICS"
            ].status,
            "pass",
        )

        other_semantic, other_causal = self.reviews(a, verdict="fail")
        result = self.evaluate(
            a,
            semantic=tuple(semantic + other_semantic),
            causal=tuple(causal + other_causal),
        )
        self.assertEqual(result["CASE_SEMANTICS"].status, "unknown")
        self.assertEqual(result["REASONING_CAUSAL"].status, "unknown")
