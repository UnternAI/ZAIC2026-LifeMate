from __future__ import annotations
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch


class ProcessDeath(BaseException):
    pass


class Opener:
    def __init__(self, packet, invalid=False): self.calls, self.packet, self.invalid = 0, packet, invalid


class GenerateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.out = Path(self.temp.name)
        self.rows = fixture(self.out)
    def tearDown(self): self.temp.cleanup()
    def run_it(self, c=None, **kwargs): return g.run(self.out, client=c, token_count=lambda _: 8, dry_run=False, **kwargs)
    def test_complete89_and_duplicate_no_resend(self):
        c, opener = client(self.rows[0]['packet'])
        self.assertEqual(self.run_it(c)['stage'], 'complete')
        self.assertEqual(opener.calls, 89)
        self.assertEqual(self.run_it(c)['stage'], 'complete')
        self.assertEqual(opener.calls, 89)
        self.assertTrue(g.verify_confirmed(self.out, self.rows[0]['key']))
    def test_protocol_halt_survives_restart(self):
        c, opener = client(self.rows[0]['packet'], invalid=True)
        self.assertEqual(self.run_it(c)['stage'], 'halted_protocol')
        self.assertEqual(self.run_it(c)['stage'], 'halted_protocol')
        self.assertEqual(opener.calls, 1)
    def test_lock(self):
        with g.run_lock(self.out):
            with self.assertRaises(RuntimeError): self.run_it()
    def test_source_and_prompt_drift(self):
        c, _ = client(self.rows[0]['packet'])
        self.run_it(c)
        with patch.object(g, 'prompt_text', return_value='changed'):
            with self.assertRaises(ValueError): self.run_it(c)
    def test_confirmed_freeze_crashes_reconcile(self):
        for boundary in ('before_freeze','after_freeze','before_stage_persist'):
            with self.subTest(boundary=boundary), tempfile.TemporaryDirectory() as directory:
                out = Path(directory); rows = fixture(out); c, opener = client(rows[0]['packet'])
                def hook(stage):
                    if stage == boundary: raise ProcessDeath()
                with self.assertRaises(ProcessDeath): g.run(out, client=c, token_count=lambda _: 8, dry_run=False, crash_hook=hook)
                self.assertEqual(g.run(out, client=c, token_count=lambda _: 8, dry_run=False)['stage'], 'complete')
                self.assertEqual(opener.calls, 89)
    def test_post_smoke_uncertainty_halts_durably(self):
        c, opener = client(self.rows[0]['packet'])
        stages = []
        with self.assertRaises(ProcessDeath): self.run_it(c, crash_hook=hook)
        self.assertEqual(stages[0], 'capability')
        self.assertEqual(stages[1:7], ['smoke']*6)
        self.assertEqual(stages[7], 'running')
        self.assertEqual(self.run_it(c)['stage'], 'halted_uncertain')
        self.assertEqual(self.run_it(c)['stage'], 'halted_uncertain')
        self.assertEqual(opener.calls,7)
    def test_post_smoke_protocol_failure_no_continuation(self):
        c, opener = client(self.rows[0]['packet'])
        original = opener.open
        def changing(request, timeout):
            if opener.calls == 7: opener.invalid = True
            return original(request, timeout)
        opener.open = changing
        self.assertEqual(self.run_it(c)['stage'],'halted_protocol')
        self.assertEqual(self.run_it(c)['stage'],'halted_protocol')
        self.assertEqual(opener.calls,8)
    def test_bound_response_independent_protocol(self):
        c, opener = client(self.rows[0]['packet'],invalid=True)
        self.run_it(c)
        key = self.rows[0]['key']
        self.assertTrue(g.verify_bound_response(self.out,key))
        self.assertFalse(g.verify_confirmed(self.out,key))
    def test_failed_freeze_before_stage_persist_halts(self):
        c, opener = client(self.rows[0]['packet'], invalid=True)
        def hook(stage):
            if stage == 'before_stage_persist': raise ProcessDeath()
        with self.assertRaises(ProcessDeath): self.run_it(c, crash_hook=hook)
        self.assertEqual(self.run_it(c)['stage'], 'halted_protocol')
        self.assertEqual(opener.calls, 1)

if __name__ == '__main__': unittest.main()
