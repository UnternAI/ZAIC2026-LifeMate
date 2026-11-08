import copy,json,tempfile,unittest
from pathlib import Path
from io import BytesIO
from feedback_harness.explicit_terra import request_body,collect_response,audit_exchange,make_capture,INSTRUCTIONS
from api_pipeline.store import digest

class ExplicitTerraTests(unittest.TestCase):
    def test_capture_uses_actual_server_identity_and_keeps_input_output_binding(self):
        x=self.exchange();p=make_capture(x,self.messages(),{'approved':True})
        self.assertEqual(p['runtime_run_id'],'resp_actual');self.assertEqual(p['input_hash'],digest(self.messages()));self.assertEqual(p['output'],{'approved':True})
        from feedback_harness.audits import validate_call
        self.assertEqual(validate_call(p,self.messages(),{'approved':True},'resp_actual',{digest(p)})['status'],'pass')
        self.assertEqual(validate_call(p,self.messages(),{'approved':False},'resp_actual',{digest(p)})['status'],'fail')

    def test_client_scope_does_not_claim_full_provider_prompt_capture(self):
        p=make_capture(self.exchange(),self.messages(),{'approved':True})
        self.assertEqual(p.get('origin'),'stateless_api_capture')
        self.assertNotIn('capture_complete',p)
        self.assertEqual(p.get('capture_scope'),'complete_client_supplied_api_context')


    def test_a_self_fabricated_exchange_cannot_enter_collector_registry(self):
        from feedback_harness.explicit_terra import admit_capture
        from feedback_harness.ledger import Ledger
        with tempfile.TemporaryDirectory()as d:
            l=Ledger(Path(d)/'controller.sqlite');p=make_capture(self.exchange(),self.messages(),{'approved':True})
            with self.assertRaises(ValueError):admit_capture(l,p,expected_role='reviewer',expected_family='f',approved_collector_hash='pinned')
            l.close()


if __name__=='__main__':unittest.main()
