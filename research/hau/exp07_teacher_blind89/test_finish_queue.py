from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


COUNTER = lambda text:8


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.base = Path(self.temp.name)
        self.parent,self.child,self.zip,self.rows = parent_fixture(self.base)
        self.original = {n:sha(v) for n,v in c.file_map(self.parent).items()}
        self.ziphash = sha(self.zip.read_bytes())
    def tearDown(self): self.temp.cleanup()
    def initialize(self): return c.initialize(self.parent,self.child,authorize(),self.zip,token_count=COUNTER)
    def run_it(self,cl=None,**kwargs): return c.run(self.child,client=cl,token_count=COUNTER,dry_run=False,**kwargs)
    def test_dry_run0_and_explicit_authorization(self):
        with self.assertRaises(ValueError): c.initialize(self.parent,self.child,{},self.zip,token_count=COUNTER)
        self.initialize()
        with patch('urllib.request.build_opener',side_effect=AssertionError('network')):
            result = c.run(self.child,token_count=COUNTER)
        self.assertEqual(result['network_requests'],0); self.assertEqual(result['global_reserved'],7)
    def test_only82_global89_and_parent_immutable_duplicate_no_resend(self):
        self.initialize(); cl,opener = client(self.rows[0]['packet'])
        self.assertEqual(self.run_it(cl)['stage'],'complete'); self.assertEqual(opener.calls,82)
        self.assertEqual(self.run_it(cl)['global_reserved'],89); self.assertEqual(opener.calls,82)
        self.assertEqual(self.original,{n:sha(v) for n,v in c.file_map(self.parent).items()})
        self.assertEqual(self.ziphash,sha(self.zip.read_bytes()))
        self.assertEqual(c.verify_files(c.file_map(self.child),COUNTER)['additional_reserved'],82)
    def test_no_second_child_claim(self):
        self.initialize()
        with self.assertRaises(ValueError): c.initialize(self.parent,self.base/'another',authorize(),self.zip,token_count=COUNTER)
        with self.assertRaises(ValueError): self.initialize()

        moved = self.base/'moved'; self.child.rename(moved)
        with self.assertRaises(ValueError): self.initialize()
    def test_other_candidate_protocol_failure_continues(self):
        self.initialize(); cl,opener = client(self.rows[0]['packet'])
        original = opener.open
        def wrong(request,timeout):
            response = original(request,timeout); value = g.strict_json(response.raw)
            value['model'] = 'wrong-model'; response.raw = encode(value); return response
        opener.open = wrong
        self.assertEqual(self.run_it(cl)['stage'],'complete')
        self.assertEqual(self.run_it(cl)['stage'],'complete'); self.assertEqual(opener.calls,82)
        self.assertEqual(c.verify_files(c.file_map(self.child),COUNTER)['stage'],'complete')

    def test_http_rejection_halts_no_resend(self):
        import urllib.error
        self.initialize(); cl,opener=client(self.rows[0]['packet'])
        opener.open=reject
        self.assertEqual(self.run_it(cl)['stage'],'halted_protocol')
        self.assertEqual(self.run_it(cl)['stage'],'halted_protocol')
        self.assertEqual(opener.calls,1)
        self.assertEqual(c.verify_files(c.file_map(self.child),COUNTER)['stage'],'halted_protocol')

    def test_confirmation_freeze_crash_reconciles_no_resend(self):
        for boundary in ('before_freeze','after_freeze','before_stage_persist'):
            with self.subTest(boundary=boundary),tempfile.TemporaryDirectory() as directory:
                parent,child,z,rows = parent_fixture(Path(directory)); c.initialize(parent,child,authorize(),z,token_count=COUNTER)
                cl,opener = client(rows[0]['packet'])
                def hook(stage):
                    if stage==boundary: raise ProcessDeath()
                with self.assertRaises(ProcessDeath): c.run(child,client=cl,token_count=COUNTER,dry_run=False,crash_hook=hook)
                self.assertEqual(c.run(child,client=cl,token_count=COUNTER,dry_run=False)['stage'],'complete')
                self.assertEqual(opener.calls,82)
    def test_lock_blocks_parallel_run(self):
        self.initialize()
        with g.run_lock(self.child):
            with self.assertRaises(RuntimeError): self.run_it()

if __name__=='__main__':unittest.main()
