from __future__ import annotations
import copy,hashlib,json
from api_pipeline.store import digest
from common.scoring import score_sample
from thinking_quality.lineage import LineagePolicy,verify_lineage
from .audits import validate_context,validate_call
from .models import receipt
from .ledger import Conflict

class SavedTeacher:


    def rollout(self):return copy.deepcopy(self._rollout)
    def decision_turns(self):return [t for i,t in enumerate(self.turns)if t['tool_calls']or i==0]

class GateServices:
    def __init__(self,bundle,*,trusted_exports,lineage_policy=None,renderer=None,oracle=None):
        self.bundle=bundle;self.trusted=set(trusted_exports);self.policy=lineage_policy
        self.renderer,self.oracle=renderer,oracle


    def split(self,teacher):
        r=self.bundle.get('lineage')
        if not self.policy or not r:return receipt('unknown',['lineage_registry_or_evidence_missing'])
        if r.get('source_record_hash')!=digest(teacher.record):return receipt('fail',['lineage_record_hash_mismatch'])
        v=verify_lineage(r,self.policy)
        return receipt('pass'if v['passed']else'fail',v['reasons'],source_hash=digest(r),policy_hash=self.policy.digest)

    def as_dict(self):
        reviews={int(k):v for k,v in self.bundle.get('reviews',{}).items()}
        return {'CASE_SEMANTICS':self.semantic,'SPLIT':self.split,'trusted_context_exports':self.trusted,'reviewers':reviews,'renderer':self.renderer,'oracle':self.oracle,'evidence_version':digest({'bundle':self.bundle,'trusted':sorted(self.trusted),'policy':self.policy.digest if self.policy else None})}
