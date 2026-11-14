import json
import multiprocessing
import tempfile
import unittest
from pathlib import Path

from scripts.authored_quality.quality_ledger import (
    QualityLedger, QualityVerdict, Feedback, RepairAttempt, Regrade, Disposition,
    ADAPTER, read_records, round_table, set_quality_md, assert_request_isolation,
    assert_feedback_roots_isolated, summarize,
)


class LedgerTests(unittest.TestCase):
    def tearDown(self):self.tmp.cleanup()
    def feedback(self,**kw):return self.l.open_feedback(self.verdict(), 'count=1','count=0','author',**kw)
    def test_idempotent_append(self):self.assertEqual(self.verdict(),self.verdict());self.assertEqual(len(self.l.records()),1)
    def test_two_processes_append(self):
        ctx=multiprocessing.get_context('spawn');ps=[ctx.Process(target=append_worker,args=(str(self.root),i*12)) for i in range(2)]
        for p in ps:p.start()
        for p in ps:p.join(20);self.assertEqual(p.exitcode,0)
        self.assertEqual(len(self.l.records()),24)
    def test_missing_first_failure(self):
        self.verdict(source='backfill',gate_version='unrecorded',reason_codes=[])
        self.assertEqual(self.l.records()[0].reason_codes,['unmapped:first_failure'])
    def test_fail_requires_evidence(self):
        with self.assertRaises(ValueError):self.verdict(evidence_refs=[])
    def test_fail_requires_code(self):
        with self.assertRaises(ValueError):self.verdict(reason_codes=[])
    def test_feedback_role_isolation(self):
        for role in ['blind_solver','blind_planner','judge','teacher','TEACHER']:
            with self.subTest(role=role),self.assertRaises(ValueError):self.feedback(visible_to=[role])
    def version_repairs(self,phase,n):
        for i in range(n):
            v=self.verdict(step=i,version=f'v{i}');f=self.l.open_feedback(v,'count=1','count=0','author')
            self.l.record_repair(f,'LABEL',f'v{i}',f'v{i+1}',f'diff{i}',{},phase=phase)
    def test_route_refused(self):
        with self.assertRaises(ValueError):self.repair(route='TEXT')
    def test_prefix_keep_refused(self):
        with self.assertRaises(ValueError):self.repair(prefix_changed={0:True},kept_thinking_steps=[0])
    def test_later_prefix_keep_refused(self):
        with self.assertRaises(ValueError):self.repair(prefix_changed={0:True,1:False},kept_thinking_steps=[1])
    def test_isolation_solver_and_teacher(self):
        for field in ['solver','teacher']:
            self.assertTrue(assert_request_isolation(lambda j:{field:j['payload']},{'payload':1}))
            with self.assertRaises(ValueError):assert_request_isolation(lambda j:j,{'payload':1})
    def test_process_readable_roots(self):
        with self.assertRaises(ValueError):assert_feedback_roots_isolated(self.root,[],self.root/'_feedback')


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def write(self,name,obj,lines=False):
        p=self.root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(''.join(json.dumps(x)+'\n' for x in obj) if lines else json.dumps(obj));return p

from collections import Counter


class AdditionalContractTests(unittest.TestCase):
    setUp=LedgerTests.setUp
    tearDown=LedgerTests.tearDown
    verdict=LedgerTests.verdict
    feedback=LedgerTests.feedback
    repair=LedgerTests.repair
    def test_unknown_backfill_evidence_retained(self):
        self.verdict(source='backfill',gate_version='unrecorded',verdict='unknown',reason_codes=['gate_not_run'],evidence_refs=[])
        self.assertEqual(self.l.records()[0].verdict,'unknown')
    def test_changed_repair_input_refused(self):
        with self.assertRaises(ValueError):self.repair(input_version='unrelated')


class AdapterFixtureTests(unittest.TestCase):
    setUp=ReaderTests.setUp
    tearDown=ReaderTests.tearDown
    write=ReaderTests.write


class RepairCompletionTests(unittest.TestCase):
    setUp=LedgerTests.setUp
    tearDown=LedgerTests.tearDown
    verdict=LedgerTests.verdict
    feedback=LedgerTests.feedback
    repair=LedgerTests.repair


class SetUnknownTests(unittest.TestCase):
    setUp=LedgerTests.setUp
    tearDown=LedgerTests.tearDown
    verdict=LedgerTests.verdict


if __name__=='__main__':unittest.main()
