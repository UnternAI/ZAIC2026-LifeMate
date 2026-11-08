import unittest


class LengthPolicyAuditTests(unittest.TestCase):


    def test_null_and_incomplete_json_are_length_compatible_only(self):
        for content in (None, '{"rationale":', 'malformed'):
            raw, observed = self.audit(content)
            self.assertTrue(continuation.length_only(raw, observed))
            self.assertEqual(observed['status'], 'failed')
            self.assertIsNone(observed['candidate'])


if __name__ == '__main__': unittest.main()
