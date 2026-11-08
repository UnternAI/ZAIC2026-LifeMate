import copy,json,os,tempfile,unittest,zipfile,hashlib
from io import BytesIO
from unittest.mock import patch
from pathlib import Path
from api_pipeline.store import digest
from api_pipeline.runtime import SyntheticRuntime
from feedback_harness.ledger import Ledger,Conflict
from feedback_harness.teacher import TeacherSession,teacher_dispatch
from feedback_harness.audits import validate_call,review_dispatch
from feedback_harness.services import GateServices,semantic_dispatch,SavedTeacher
from feedback_harness.workflow import Controller
from feedback_harness.curriculum import coverage_projection
from feedback_harness.checkpoint import import_packet
from test_feedback_teacher import case,fixture_capture_verifier
from thinking_quality.causal import audit_input
from feedback_harness.transport import RuntimeOracle

class ReviewFixes(unittest.TestCase):


    def test_two_attempts_same_case_do_not_conflict_feedback_keys(self):
        a=self.finish();c=Controller(self.l);c.evaluate(a,{})
        b=self.finish();c.evaluate(b,{})
        self.assertEqual(len([e for e in self.l.events()if e['type']=='evaluated']),2)

    def test_identical_evaluation_reuses_previous_feedback_route(self):
        s=self.finish();c=Controller(self.l);a=c.evaluate(s,{});n=len(self.l.events());b=c.evaluate(s,{})
        self.assertEqual(len(self.l.events()),n);self.assertEqual(a,b)


if __name__=='__main__':unittest.main()
