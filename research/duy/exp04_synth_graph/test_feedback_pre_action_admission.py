import copy,hashlib,json,os,tempfile,unittest,uuid
from pathlib import Path
from api_pipeline.runtime import SyntheticRuntime
from api_pipeline.store import digest
from feedback_harness.admission import teacher_capture_verifier
from feedback_harness.explicit_terra import MODEL,URL,request_body,make_capture
from feedback_harness.ledger import Ledger,Conflict
from feedback_harness.teacher import TeacherSession,teacher_dispatch
from test_feedback_teacher import case


class PreActionAdmissionTests(unittest.TestCase):


    def reject_without_tools(self,response,proof):
        with self.assertRaises(ValueError):self.teacher.submit(response,capture=proof)
        self.assertEqual(self.teacher.session.get_tool_calls(),[])
        self.assertFalse(any(e['type']=='tool_intent'for e in self.ledger.events()))

    def test_admitted_exact_current_job_executes_once(self):
        response,proof=self.capture();a=self.teacher.submit(response,capture=proof);b=self.teacher.submit(response,capture=proof)
        self.assertEqual(a,b);self.assertEqual(len(self.teacher.session.get_tool_calls()),1)
        self.assertEqual(self.teacher.turns[0]['pre_action_capture_admission']['context_hash'],digest(proof))


    def test_other_family_rejected(self):
        response,proof=self.capture(family='other-family');self.reject_without_tools(response,proof)

    def test_other_role_rejected(self):
        response,proof=self.capture(role='semantic-auditor');self.reject_without_tools(response,proof)

    def test_wrong_run_identity_rejected(self):
        response,proof=self.capture();response['provider_run_id']='resp_other';self.reject_without_tools(response,proof)

    def test_wrong_model_identity_rejected(self):
        response,proof=self.capture();response['model_id']='other-model';self.reject_without_tools(response,proof)

    def test_missing_intent_chain_rejected(self):
        response,proof=self.capture();proof=copy.deepcopy(proof);proof['exchange']['invocation_nonce']='missing'
        proof['exchange_hash']=digest(proof['exchange']);self.reject_without_tools(response,proof)


if __name__=='__main__':unittest.main()
