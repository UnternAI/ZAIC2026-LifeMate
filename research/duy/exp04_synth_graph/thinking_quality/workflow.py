from __future__ import annotations
import asyncio
import json
from pathlib import Path
from workflows import Workflow,step
from workflows.events import StartEvent,StopEvent,Event
from api_pipeline.graphs import author_graph
from api_pipeline.runtime import SyntheticRuntime
from .dependencies import dependency_report
from .verify import verify_episode
from api_pipeline.store import digest


def reference_hops(reference,results):
    turns=[];offset=0
    for i,step in enumerate(reference):
        calls=step['calls'];n=len(calls)
        turns.append({'turn_id':i,'tool_calls':calls,'tool_results':results[offset:offset+n]});offset+=n
    return dependency_report(turns,min_chain_nodes=3)


class MultiHopRuntime(SyntheticRuntime):
    def prepare(self,eid,case):
        if case.history:raise ValueError('fresh multihop curriculum requires zero initial history')
        record=super().prepare(eid,case)
        hops=reference_hops([s.model_dump() for s in case.reference],record['label']['tool_results'])
        if not hops['passed']:raise ValueError('reference lacks three dependent turns: '+str(hops['max_chain_nodes']))
        return record


class MultiHopAuthor:
    def __init__(self,provider):self.provider=provider


class NativeSolved(Event):data:dict


class VerifiedThinkingWorkflow(Workflow):
    def __init__(self,*,runtime,provider,store,policy,lineage,renderer,oracle,reviewer,reviewers,job,timeout=1800):
        super().__init__(timeout=timeout)
        self.tool_runtime,self.store,self.policy=runtime,store,policy
        self.lineage,self.renderer,self.oracle=lineage,renderer,oracle
        self.reviewer,self.reviewers,self.job=reviewer,reviewers,job
        self.author=author_graph(MultiHopAuthor(provider),runtime,3)


    @step
    async def verify_and_save(self,ev:NativeSolved)->StopEvent:
        data=ev.data
        if not data.get('error'):
            lineage={**self.lineage,'source_record_hash':digest(data['record'])}
            self.store.write(self.store.episode(data['id'])/'lineage.json',lineage)
            verified=await verify_episode(data['record'],data['rollout'],lineage,policy=self.policy,
                renderer=self.renderer,oracle=self.oracle,reviewer=self.reviewer,reviewers=self.reviewers,
                catalog=self.tool_runtime.tools)
            data.update(verified)
        self.store.write(self.store.episode(data['id'])/'quality.json',data)
        return StopEvent(result=data)
