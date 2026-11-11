import asyncio
from copy import copy
from types import SimpleNamespace

from modules.datagen.thinking.agent.agent_protocol_feedback import ProtocolFeedbackBackend
from modules.datagen.thinking.model.protocol import ProtocolCheck


def check(criterion='ONE_CALL', status='fail', code='multi_call'):
    return ProtocolCheck(criterion=criterion, status=status, reason_codes=(code,))


class Teacher:
    async def decide(self, capture, prior, *, resample):
        self.calls.append((self.suffix, resample))
        return prior[0]


def test_noncallable_checker_rejected_before_any_provider_call():
    import pytest
    teacher = Teacher()
    with pytest.raises(TypeError,match='callable'):
        ProtocolFeedbackBackend(teacher, None)
    assert teacher.calls == []
