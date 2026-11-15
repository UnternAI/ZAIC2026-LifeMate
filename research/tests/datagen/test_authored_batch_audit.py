import asyncio
import json
from collections import Counter

import pytest
from modules.datagen.authored_flow.audit import Ledger, judge_cases, DeliveryUnknown, ConfirmedNotSent, DefaultAsk


def judge(tmp_path, answers, *, votes=2):
    calls = []
    async def ask(s,u):
        calls.append((s,u))
        value = answers.pop(0)
        if isinstance(value, Exception):
            raise value
        return (value if isinstance(value,str) else json.dumps(value)), {}
    ledger = Ledger(tmp_path / 'ledger.sqlite')
    result = asyncio.run(judge_cases(CASE, ask=ask, ledger=ledger, votes=votes))
    return result, ledger, calls


def test_resume_never_reasks_captured_votes(tmp_path):
    (rows, errors), ledger, calls = judge(tmp_path, [OK, ConfirmedNotSent('rejected')])
    assert not rows and errors[0]['status'] == 'unknown'
    assert ledger.counts() == {'captured': 1, 'not_sent': 1}
    ledger.close()
    (rows, errors), ledger, calls = judge(tmp_path, [OK])
    assert not errors and rows[0]['verdict'] == 'ok' and len(calls) == 1
    ledger.close()
    (rows, errors), ledger, calls = judge(tmp_path, [])
    assert len(calls) == 0 and rows[0]['verdict'] == 'ok'
    ledger.close()


def test_cancellation_retains_dispatch(tmp_path):
    async def run():
        ledger = Ledger(tmp_path / 'ledger.sqlite')
        entered = asyncio.Event()
        async def ask(s,u):
            entered.set()
            await asyncio.Future()
        task = asyncio.create_task(ledger.request('key','sha',ask,'system','user'))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert ledger.get('key')['status'] == 'delivery_unknown'
        ledger.close()
    asyncio.run(run())


def test_second_controller_cannot_dispatch_reserved_vote(tmp_path):
    async def run():
        a=Ledger(tmp_path/'ledger.sqlite')
        b=Ledger(tmp_path/'ledger.sqlite')
        entered=asyncio.Event()
        release=asyncio.Event()
        calls=[]
        async def ask(s,u):
            calls.append(1)
            entered.set()
            await release.wait()
            return json.dumps(OK),{}
        task=asyncio.create_task(a.request('same','sha',ask,'s','u'))
        await entered.wait()
        with pytest.raises(DeliveryUnknown):
            await b.request('same','sha',ask,'s','u')
        release.set()
        await task
        assert len(calls)==1
        assert (await b.request('same','sha',ask,'s','u'))[0]==json.dumps(OK)
        assert len(calls)==1
        a.close();b.close()
    asyncio.run(run())
