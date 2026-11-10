from dataclasses import replace

import pytest
from gates_fixtures import act_case, act_rollout, make_ctx, with_turn

from lmgen.contracts import ArtifactRef, GateResult
from lmgen.gates import make_result
from lmgen.gates.registry import (GATES, KINDS, BEHAVIOURS, REQUIRED, conditional_gates, evaluate, required_for,
                                  verdict)
from lmgen.schemas.work import Gold

H = "a" * 64


def ext(ctx, name):
    return make_result(ctx, name, "pass", ["ok"], {"external": name}, ext)


def test_a_raising_gate_becomes_unknown_not_a_crash(tmp_path):
    ctx = full_ctx(tmp_path)
    ctx.lb_score = lambda *a: 1 / 0
    results = {r.name: r for r in evaluate(act_case(), act_rollout(), ctx)}
    assert results["LB_SCORE"].status == "unknown" and results["LB_SCORE"].reason_codes == ("exception:ZeroDivisionError",)


def test_gate_results_carry_hashes_and_evidence(tmp_path):
    ctx = make_ctx(tmp_path)
    r = GATES["STATE_HASH"](act_case(), act_rollout(), ctx)
    assert isinstance(r, GateResult) and len(r.input_hash) == len(r.checker_hash) == len(r.criteria_hash) == 64
    assert ctx.blobs.get_json(r.evidence_refs[0].sha256)["gate"] == "STATE_HASH"
    with pytest.raises(ValueError):
        GateResult(name="x", status="pass", reason_codes=("ok",), input_hash=H, checker_hash=H, criteria_hash=H,
                   evidence_refs=())
    assert ArtifactRef(sha256=H, uri="u", size_bytes=1)
