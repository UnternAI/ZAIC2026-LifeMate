import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from modules.datagen.agents.lookup_normalizer import normalize_lookup_scope


def invoke(data, **kwargs):
    capture, candidate, teacher = data
    kwargs.setdefault("check_served_model", lambda *args: None)
    return asyncio.run(
        normalize_lookup_scope(
            capture, candidate, teacher=teacher, key="attempt/lookup", **kwargs
        )
    )


def test_exact_candidate_bypasses_normalizer(wire):
    data = inputs()
    del data[1]["narrowing"]
    assert invoke(data) is None
    assert wire[1].call_count == 0


def test_expert_normalizer_actual_json_schema_request_names_json(wire):
    _, send = wire
    invoke(inputs(), expert_prompts=True)
    request = send.call_args.args[1]
    assert request.json_schema
    assert any(
        "json" in message.get("content", "").lower() for message in request.messages
    )


def test_normalizer_prepares_before_audit_and_send(wire):
    from dataclasses import replace

    _, send = wire
    data = inputs()
    events = []

    def prepare(request):
        assert send.call_count == 0
        events.append("prepare")
        return replace(request, max_tokens=777)

    def audit(request):
        assert request.max_tokens == 777 and send.call_count == 0
        events.append("audit")

    data[2].prepare_request, data[2].audit_request = prepare, audit
    invoke(data)
    assert events == ["prepare", "audit"]
    assert send.call_args.args[1].max_tokens == 777


def test_normalizer_overflow_prevents_audit_and_reservation(wire):
    from modules.datagen.evaluation.request_budget import RenderEnvelope
    from modules.datagen.evaluation.request_budget import RenderEnvelopeOverflow

    _, send = wire
    data = inputs()
    renderer = SimpleNamespace(
        render=lambda *args: "rendered", count_tokens=lambda text: 16384
    )
    data[2].prepare_request = RenderEnvelope(renderer)
    audits = []
    data[2].audit_request = audits.append
    with pytest.raises(RenderEnvelopeOverflow):
        invoke(data)
    assert audits == []
    send.assert_not_called()
