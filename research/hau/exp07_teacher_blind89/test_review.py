import copy
import hashlib
from pathlib import Path
import unittest
import tempfile
from unittest.mock import patch
try:
    from . import review
except ImportError:
    import review


class ReviewTests(unittest.TestCase):


    def test_status_unknown_and_rationale_unchanged(self):
        packet, blind, _ = fixture()
        blind['rationale'] = '  "original"\n'
        blind['evidence_status'] = 'unknown'
        body, _ = review.neutral_envelope(packet, blind)
        self.assertEqual(body['assessment_target']['rationale'], blind['rationale'])
        self.assertEqual(body['assessment_target']['evidence_meaning'], 'unresolved')


    def test_isolation_and_empty_rationale_fail_closed(self):
        packet, blind, _ = fixture()
        body, _ = review.neutral_envelope(packet, blind)
        record = judgment(body)
        self.assertTrue(review.validate_assessment(record, body)['valid'])
        record['reviewer']['access_evidence'] = None
        self.assertFalse(review.validate_assessment(record, body)['valid'])
        body['assessment_target']['rationale'] = ''
        record = judgment(body)
        self.assertIn('empty_rationale_not_clean', review.validate_assessment(record, body)['errors'])


    def test_claim_contradiction_not_clean(self):
        packet, blind, _ = fixture()
        body, _ = review.neutral_envelope(packet, blind)
        record = judgment(body)
        record['claims'][0].update(assessment='contradicted', severity='minor')
        self.assertIn('unsupported_rationale_not_clean', review.validate_assessment(record, body)['errors'])

    def test_punctuation_is_protocol_only(self):
        packet, blind, _ = fixture()
        body, _ = review.neutral_envelope(packet, blind)
        record = judgment(body)
        record['protocol_issues'] = ['excerpt_quote_punctuation_difference']
        self.assertTrue(review.validate_assessment(record, body)['valid'])
        self.assertEqual(record['axes']['factual_entailment'], 'clean')


if __name__ == '__main__': unittest.main()
