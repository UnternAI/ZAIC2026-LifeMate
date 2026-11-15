import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from modules.datagen.sft.packages.manifest import digest, file_ref, scope_digest
from modules.datagen.sft.packages.verify import REQUIRED_GATES, verify_package, verify_view
from modules.datagen.sft.packages.acceptance import evaluate_acceptance


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False) + '\n')


class PackageTests(unittest.TestCase):


    def codes(self): return ' '.join(self.verify()['errors']+self.verify()['blockers'])
    def test_valid_package(self): self.assertTrue(self.verify()['release_ready'])
    def test_unknown_gate_cannot_release(self):
        del self.p['gates']['semantic_audit'];self.assertFalse(self.verify()['release_ready']);self.assertIn('gate_unknown',self.codes())
    def test_stale_selection(self): self.p['selection_identity']='old';self.assertIn('stale_selection',self.codes())
    def test_duplicate_row(self): self.rows.append(self.rows[0]);self.refresh();self.assertIn('duplicate_row',self.codes())
    def test_missing_terminal_after_filter(self): self.rows.pop();self.index.pop();self.refresh();self.assertIn('required_steps',self.codes())
    def test_missing_call_after_filter(self): self.rows.pop(0);self.index.pop(0);self.refresh();self.assertIn('required_steps',self.codes())
    def test_wrong_behaviour(self): self.rows[-1]['behaviour']='call';self.refresh();self.assertIn('required_steps',self.codes())
    def test_unknown_lineage(self): self.episodes[0]['lineage_ids']=None;self.refresh();self.assertIn('lineage_unknown',self.codes())
    def test_case_count_mismatch(self): self.p['counts']['cases']=2;self.assertIn('count_mismatch',self.codes())
    def test_tokens_block(self):
        self.index[0]['tokens']=16385;self.refresh();self.assertIn('token_budget',self.codes())
    def test_unsupported_recovery(self):
        self.p['requires_recovery_support']=True;self.p['gates'].pop('recovery_support', None);self.assertIn('gate_unknown:recovery_support',self.codes())
    def test_stage_completion_does_not_override_gate(self):
        self.p['gates']={};r=self.verify();self.assertTrue(r['integrity_pass']);self.assertTrue(r['stage_complete']);self.assertFalse(r['release_ready'])


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.addCleanup(self.tmp.cleanup)
    def results(self):
        return [dict(case_id=s+str(i),slices=[s],baseline=(0 if s=='new_only' else 1),candidate=1) for s in ['old_only','new_only','mixed','ask','empty'] for i in range(3)]
    def evaluate(self,c,p): return evaluate_acceptance(c,p,self.root)
    def test_paired_gain_preservation(self): self.assertTrue(self.evaluate(self.config(),self.results())['accepted'])
    def test_old_regression(self):
        x=self.results();x[0]['candidate']=0;self.assertFalse(self.evaluate(self.config(x),x)['accepted'])
    def test_missing_slice_or_pair(self):
        x=self.results()[3:];self.assertFalse(self.evaluate(self.config(x),x)['accepted']);x=self.results();x[0].pop('baseline');self.assertFalse(self.evaluate(self.config(),x)['accepted'])
    def test_unpinned_stack(self):
        x=self.config();x['fixed_stack']['initial_checkpoint']=None;self.assertFalse(self.evaluate(x,self.results())['accepted'])
    def test_independence_required(self):
        x=self.config();x['dev_lineage_disjoint']=False;self.assertFalse(self.evaluate(x,self.results())['accepted'])
    def test_case_can_belong_to_app_and_behaviour_slices(self):
        p=self.results();p[0]['slices']=['old_only','ask'];self.assertTrue(self.evaluate(self.config(p),p)['accepted'])
    def test_single_pair_cannot_pass(self):
        p=[r for r in self.results() if r['case_id'].endswith('0')];self.assertFalse(self.evaluate(self.config(p),p)['accepted'])

if __name__=='__main__': unittest.main()
