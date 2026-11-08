import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import reviewer_feedback as f
from blind_benchmark import load_bank, materialize_candidate
from blind_contract import teacher_packet
from reviewer_v2 import validate_review_v2, ReviewerV2


class ReviewerFeedbackTests(unittest.TestCase):
    def test_v2_derived_verdict_and_all_targets(self):
        task,raw=example();packet={k:task['payload'][k] for k in ('visible_input','evidence_index')}
        self.assertEqual(validate_review_v2(raw,packet,task['payload']['candidate'])['verdict'],'pass')
        raw['claims'][2].update(assessment='contradicted',severity='major',issue_type='status')
        self.assertEqual(validate_review_v2(raw,packet,task['payload']['candidate'])['verdict'],'flag')
        raw['claims'].pop()
        self.assertFalse(validate_review_v2(raw,packet,task['payload']['candidate'])['valid'])

    def test_model_verdict_not_accepted_or_reconciled(self):
        task,raw=example();packet={k:task['payload'][k] for k in ('visible_input','evidence_index')}
        raw['verdict']='pass'
        self.assertFalse(validate_review_v2(raw,packet,task['payload']['candidate'])['valid'])


    def test_success_preserves_raw_and_derives_without_feedback(self):
        task,raw=example()
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);(out/'results').mkdir()
            with patch.object(f,'wire_call',return_value=(raw,{})) as wire:
                got=f.process(out,task,None,None)
            self.assertEqual(got['raw_review'],raw)
            self.assertTrue(got['review']['valid'])
            self.assertEqual(wire.call_count,1)
            self.assertEqual(set(wire.call_args.args[1]),{'visible_input','evidence_index','candidate'})


if __name__=='__main__':unittest.main()
