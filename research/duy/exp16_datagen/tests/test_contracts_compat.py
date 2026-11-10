import importlib

import pytest
from pydantic import ValidationError

from lmgen.contracts import ArtifactRef, GateResult, ToolCall, canonical_bytes, canonical_hash

H = "a" * 64


def test_pass_needs_evidence():
    assert _gate().status == "pass"
    with pytest.raises(ValidationError):
        _gate(evidence_refs=())
    assert _gate(status="unknown", evidence_refs=()).status == "unknown"


def test_reason_codes_and_digests_are_validated():
    with pytest.raises(ValidationError):
        _gate(reason_codes=())
    with pytest.raises(ValidationError):
        _gate(input_hash="xyz")


def test_contracts_are_frozen_and_strict():
    g = _gate()
    with pytest.raises(ValidationError):
        g.name = "other"
    with pytest.raises(ValidationError):
        ToolCall(name="a.b", arguments={}, extra=1)
    with pytest.raises(ValidationError):
        ToolCall(name="a.b", arguments={"x": float("nan")})
