from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from copy import deepcopy


class TailTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.base=Path(self.temp.name)
        self.parent,self.child,self.zip,self.rows=fixture(self.base)
        self.hashes={n:sha(v) for n,v in t.file_map(self.parent).items()}
    def tearDown(self):self.temp.cleanup()
    def initialize(self):t.initialize(self.parent,self.child,authorize(),self.zip,token_count=COUNTER)
    def run_it(self,cl=None,**kwargs):return t.run(self.child,client=cl,token_count=COUNTER,dry_run=False,**kwargs)
    def test_zero_network_dry_run_and_claim(self):
        self.initialize()
        with patch('urllib.request.build_opener',side_effect=AssertionError('network')):
            self.assertEqual(t.run(self.child,token_count=COUNTER)['network_requests'],0)
        with self.assertRaises(ValueError):self.initialize()
        self.child.rename(self.base/'moved')
        with self.assertRaises(ValueError):self.initialize()
    def test_new_timeout_halts_and_never_resends(self):
        self.initialize();cl,opener=client(self.rows[0]['packet'])
        opener.open=timeout
        self.assertEqual(self.run_it(cl)['stage'],'halted_uncertain')
        self.assertEqual(self.run_it(cl)['stage'],'halted_uncertain');self.assertEqual(opener.calls,1)
        self.assertEqual(t.verify_files(t.file_map(self.child),COUNTER)['stage'],'halted_uncertain')
    def test_reservation_crash_never_sends_reserved(self):
        self.initialize();cl,opener=client(self.rows[0]['packet'])
        def hook(stage):
            if stage=='after_budget_reserve':raise ProcessDeath()
        with self.assertRaises(ProcessDeath):self.run_it(cl,crash_hook=hook)
        self.assertEqual(self.run_it(cl)['stage'],'halted_uncertain');self.assertEqual(opener.calls,0)
        self.assertEqual(t.verify_files(t.file_map(self.child),COUNTER)['stage'],'halted_uncertain')
    def test_frozen_source_drift_denied(self):
        self.initialize()
        with patch.object(t,'__file__',str(self.zip)):
            with self.assertRaises(ValueError):t.run(self.child,token_count=COUNTER)

if __name__=='__main__':unittest.main()
