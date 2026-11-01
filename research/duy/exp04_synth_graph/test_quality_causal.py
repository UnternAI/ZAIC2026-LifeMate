import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from thinking_quality.causal import audit_input, reasoning_segments, verify_causal


class CausalTests(unittest.TestCase):

    def test_two_prefix_only_reviews_with_real_evidence_pass(self):
        p,t,a,r=self.fixture()
        v=verify_causal(p,t,a,r,required_reviewers={"judge-a","judge-b"})
        self.assertTrue(v["passed"],v)

    def test_quote_from_future_or_nonexistent_message_is_rejected(self):
        p,t,a,r=self.fixture();r[0]["segments"][0]["evidence"][0]["message_index"]=2
        self.assertFalse(verify_causal(p,t,a,r,required_reviewers={"judge-a","judge-b"})["passed"])


    def test_every_reasoning_segment_must_be_reviewed(self):
        p,t,a,r=self.fixture();r[0]["segments"].pop()
        self.assertFalse(verify_causal(p,t,a,r,required_reviewers={"judge-a","judge-b"})["passed"])

    def test_grounded_claim_needs_evidence(self):
        p,t,a,r=self.fixture();r[0]["segments"][0]["evidence"]=[]
        self.assertFalse(verify_causal(p,t,a,r,required_reviewers={"judge-a","judge-b"})["passed"])


    def test_duplicate_reviewer_is_not_independence(self):
        p,t,a,r=self.fixture();r[1]["reviewer"]="judge-a"
        self.assertFalse(verify_causal(p,t,a,r,required_reviewers={"judge-a","judge-b"})["passed"])

    def test_visible_success_does_not_make_unsupported_reasoning_pass(self):
        p,t,a,r=self.fixture();r[1]["segments"][0]["verdict"]="unsupported"
        self.assertFalse(verify_causal(p,t,a,r,required_reviewers={"judge-a","judge-b"})["passed"])


    def test_audit_packet_never_includes_future_labels_or_world(self):
        p,t,a,r=self.fixture();packet=audit_input(p,t,a)
        self.assertEqual(set(packet),{"schema_version","input_hash","prefix","reasoning","action","segments"})
        self.assertEqual(packet["prefix"],p)

    def test_review_does_not_mutate_source(self):
        p,t,a,r=self.fixture();before=copy.deepcopy((p,a,r))
        verify_causal(p,t,a,r,required_reviewers={"judge-a","judge-b"})
        self.assertEqual((p,a,r),before)

if __name__=="__main__":unittest.main()
