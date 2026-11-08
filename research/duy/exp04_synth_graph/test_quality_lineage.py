import copy
import importlib
import importlib.util
import unittest


class LineageTests(unittest.TestCase):


    def test_self_asserted_empty_lineage_cannot_bypass_recipe_registry(self):
        self.assert_rejected(self.evidence(recipe_hash="candidate-says-trusted"), "root:recipe_untrusted")

    def test_incomplete_record_fails_even_with_empty_sources(self):
        self.assert_rejected(self.evidence(complete=False), "root:lineage_incomplete")
        self.assert_rejected(self.evidence(complete=1), "root:lineage_incomplete")

    def test_missing_required_fields_fail_closed(self):
        for field in self.evidence():
            with self.subTest(field=field):
                evidence = self.evidence()
                del evidence[field]
                self.assert_rejected(evidence, f"root:missing:{field}")


    def test_source_outside_allowlist_is_rejected(self):
        self.assert_rejected(self.evidence(source_train_ids=["unknown"]), "root:source_id_not_allowed:unknown")


    def test_unknown_missing_or_wrong_policy_parent_cannot_pass(self):
        self.assert_rejected(self.evidence(parent_records=[None]), "root.parent_records[0]:record_invalid")
        self.assert_rejected(self.evidence(parent_records=[{}]), "root.parent_records[0]:missing:schema_version")
        parent = self.evidence(split_policy_hash="stale")
        self.assert_rejected(self.evidence(parent_records=[parent]), "root.parent_records[0]:split_policy_mismatch")

    def test_stale_split_policy_is_rejected(self):
        self.assert_rejected(self.evidence(split_policy_hash="stale"), "root:split_policy_mismatch")


    def test_non_mapping_root_fails_closed(self):
        self.assert_rejected(None, "root:record_invalid")

    def test_cyclic_parent_graph_is_rejected(self):
        evidence = self.evidence()
        evidence["parent_records"].append(evidence)
        self.assert_rejected(evidence, "root.parent_records[0]:cycle_detected")


if __name__ == "__main__":
    unittest.main()
