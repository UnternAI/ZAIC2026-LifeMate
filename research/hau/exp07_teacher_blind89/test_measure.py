import copy
import unittest
try:
    from . import measure, review
    from .test_review import fixture, judgment
except ImportError:
    import measure, review
    from test_review import fixture, judgment


def assessed(packets, refs, firsts, attempts):
    assembled = review.assemble_reviews(packets, refs, firsts, attempts=attempts)
    bodies = {r['review_id']: r['body'] for r in assembled['packets']}
    result = []
    for slot in assembled['assessments']:
        result.append({**slot, **judgment(bodies[slot['review_id']])})
    return result


class MeasureTests(unittest.TestCase):
    def test_typed_equal_order_absence_null_bool(self):
        self.assertTrue(measure.typed_equal({'b': 2, 'a': 1}, {'a': 1, 'b': 2}))
        for a, b in ((True, 1), (1, 1.0), ({}, {'x': None}), ([1, 2], [2, 1])):
            self.assertFalse(measure.typed_equal(a, b))


    def test_missing_historical_blocks_paired_and_full_cohort_required(self):
        packets, refs, firsts, attempts = cohort()
        refs[0]['historical'] = None
        result = measure.measure(packets, refs, firsts, expected_count=1, attempts=attempts)
        self.assertTrue(result['summary']['paired_comparison_blocked'])
        with self.assertRaises(ValueError): measure.measure(packets, refs, firsts, attempts=attempts)


if __name__ == '__main__': unittest.main()
