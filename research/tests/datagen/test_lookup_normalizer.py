import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from modules.datagen.thinking.agent.agent_lookup_normalizer import normalize_lookup_scope


def invoke(data, **kwargs):
    capture, candidate, teacher = data
    kwargs.setdefault("check_served_model", lambda *args: None)
    return asyncio.run(normalize_lookup_scope(capture, candidate, teacher=teacher, key="attempt/lookup", **kwargs))


def test_exact_candidate_bypasses_normalizer(wire):
    data = inputs()
    del data[1]["narrowing"]
    assert invoke(data) is None
    assert wire[1].call_count == 0
