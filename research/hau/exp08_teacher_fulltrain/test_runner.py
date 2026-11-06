import tempfile
from pathlib import Path
import threading
import unittest


class Client:
    def __init__(self,fail=False):self.calls=[];self.lock=threading.Lock();self.fail=fail

class QueueTests(unittest.TestCase):
    def test_arbitrary_n_complete_and_no_resend(self):
        with tempfile.TemporaryDirectory() as d:
            c=Client();out=Path(d);self.assertEqual(self.queue(out,c)['reserved_requests'],5)
            self.queue(out,c);self.assertEqual(len(c.calls),5)
    def test_systemic_failures_halt_and_no_retry(self):
        with tempfile.TemporaryDirectory() as d:
            c=Client(True);out=Path(d);result=self.queue(out,c,n=8)
            self.assertEqual(result['stage'],'halted_systemic');calls=len(c.calls)
            self.queue(out,c,n=8);self.assertEqual(len(c.calls),calls)


class FakeTime:
    def __init__(self):self.now=0.0
    def clock(self):return self.now
    def sleep(self,s):self.now+=max(s,0.01)

class MultiWorkerTests(unittest.TestCase):
    def test_concurrency_range_and_peak(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):self.queue(Path(d),ScriptedClient(),concurrency=33)
        with tempfile.TemporaryDirectory() as d:
            c=ScriptedClient();self.queue(Path(d),c,n=40,concurrency=16)
            self.assertEqual(len(c.calls),40);self.assertLessEqual(c.peak,16)

class SummaryTests(unittest.TestCase):
    def test_summary_strict_boundary(self):
        self.assertEqual(audit_summary('k',self.raw({'summary':'x'*4095}),{},len)['status'],'confirmed')
        self.assertEqual(audit_summary('k',self.raw({'summary':'x'*4096}),{},len)['status'],'failed')

if __name__=='__main__':unittest.main()
