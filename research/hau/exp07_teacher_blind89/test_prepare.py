import copy
import tempfile
from pathlib import Path
import unittest


class PrepareTests(unittest.TestCase):
    def test_prefix_exact_and_no_future_observation(self):
        sample, catalog = invented_sample()
        rows = prepare.packets(sample, catalog, 'invented', ['invented'])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['visible_input']['observations'], [])
        self.assertEqual(rows[1]['visible_input']['observations'], [{'call': sample['label']['tool_calls'][0], 'result': sample['label']['tool_results'][0]}])
        self.assertEqual(rows[1]['terminal_kind'], 'stop')
        self.assertEqual(len(rows[0]['visible_input']['catalog']['apps']), 1)
        rows[1]['visible_input']['observations'][0]['result']['invented_box'] = 9
        self.assertEqual(sample['label']['tool_results'][0]['invented_box'], 4)


    def test_misaligned_and_unavailable_calls_rejected(self):
        sample, catalog = invented_sample()
        sample['label']['tool_results'] = []
        with self.assertRaises(ValueError): prepare.packets(sample, catalog, 'invented', [])
        sample, catalog = invented_sample()
        sample['label']['tool_calls'][0]['name'] = 'unknown.execute'
        with self.assertRaises(ValueError): prepare.packets(sample, catalog, 'invented', [])


    def test_wrong_baseline_and_output_refused_before_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError): prepare.baseline_inputs(Path(tmp))
            with self.assertRaises(ValueError): prepare.prepare(Path(tmp), Path(tmp))


if __name__ == '__main__': unittest.main()
