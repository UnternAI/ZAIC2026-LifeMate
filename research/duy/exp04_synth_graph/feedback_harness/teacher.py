from __future__ import annotations
import copy,json,uuid
from api_pipeline.runtime import scalar_values
from api_pipeline.store import digest
from common.scoring import score_sample
from .ledger import Conflict


class TeacherSession:

    def _event(self,kind,payload,key=None):
        return self.ledger.append({'idempotency_key':key or self.attempt_id+':'+kind+':'+digest(payload),'type':kind,'family_id':self.family_id,'payload':payload})


    def decision_turns(self):return [t for i,t in enumerate(self.turns)if t['tool_calls']or i==0]
