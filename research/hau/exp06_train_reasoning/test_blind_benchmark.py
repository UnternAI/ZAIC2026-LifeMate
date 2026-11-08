import copy
import hashlib
import json
import unittest
from unittest.mock import patch
from blind_benchmark import (load_bank, generator_payload, reviewer_tasks, materialize_candidate,
                             validate_oracle_approval, fixture_hash, summarize, dry_run, check_generator_candidate)
from evidence_index import canonical, verify_index


class BlindBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.bank = load_bank()

    def test_fixture_inventory_and_boundary(self):
        self.assertEqual(len(self.bank['cases']), 12)
        self.assertEqual(sum(c['control'] for c in self.bank['cases']), 2)
        for case in self.bank['cases']:
            packet = generator_payload(case)
            self.assertEqual(set(packet), {'visible_input', 'evidence_index'})
            self.assertNotIn('oracle', json.dumps(packet))
            self.assertNotIn('acceptable_decisions', json.dumps(packet))
            self.assertNotIn('reviewer_candidates', json.dumps(packet))
            verify_index(packet)

    def test_review_pairs_hide_labels_and_resolve_evidence(self):
        tasks = reviewer_tasks(self.bank)
        self.assertEqual(len(tasks), 24)
        for task in tasks:
            packet = task['payload']
            self.assertEqual(set(packet), {'visible_input', 'evidence_index', 'candidate'})
            self.assertNotIn('expected_verdict', json.dumps(packet))
            ids = verify_index(packet)
            self.assertTrue(packet['candidate']['evidence_ids'])
            self.assertTrue(set(packet['candidate']['evidence_ids']) <= set(ids))


    def test_missing_results_stay_in_denominator(self):
        s = summarize(self.bank, {}, {})
        self.assertFalse(s['gate_pass'])
        self.assertEqual(s['counts']['reviewer_missing_or_invalid'], 24)
        self.assertEqual(s['counts']['generator_planned'], 12)


if __name__ == '__main__':
    unittest.main()
