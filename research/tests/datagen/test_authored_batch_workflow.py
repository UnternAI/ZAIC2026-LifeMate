import asyncio
import json
import tempfile
from pathlib import Path
import pytest
from modules.datagen.contracts.authored_batch import BatchSpec, SetSpec
from modules.datagen.pipelines.authored_batch.workflow import AuthoredBatchWorkflow
from modules.datagen.authored_flow.package import chunks, filter_package
from modules.datagen.authored_flow.gates import habit_gate
from modules.datagen.authored_flow.verdicts import verdicts


def writejl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))


def test_real_workflow_audit_and_resume(own,tmp_path,monkeypatch):
    folder,exp,cid,row,table=own

    monkeypatch.setattr(AuthoredBatchWorkflow,'_writable',lambda self,p: None)
    spec=BatchSpec(sets=[SetSpec(name='own',export=exp,kind='mixed',gates=False)], packages={'own':folder},width=3)
    calls=[]
    async def run():
        flow=AuthoredBatchWorkflow(spec,tmp_path/'run',ask=ask,from_stage='audit',until='audit')
        try:
            return await flow.run()
        finally:
            await flow.aclose()
    report=asyncio.run(run())
    assert report.counts['own']['audit']==1 and len(calls)==2
    asyncio.run(run())
    assert len(calls)==2
    assert not (exp/'reports').exists()


def test_from_think_requires_ledger_not_files(own,tmp_path,monkeypatch):
    folder,exp,cid,row,table=own
    monkeypatch.setattr(AuthoredBatchWorkflow,'_writable',lambda self,p: None)
    spec=BatchSpec(sets=[SetSpec(name='own',export=exp,kind='mixed')],filtered_packages={'own':folder})
    asyncio.run(run())
