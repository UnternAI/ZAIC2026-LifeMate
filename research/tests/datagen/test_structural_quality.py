from dataclasses import replace

import pytest

from modules.datagen.evaluation.structural_quality import (
    OwnerReceipt,
    SelectionPolicy,
    StructuralCandidate,
    TransformationAudit,
    WorkflowStep,
    audit_transformation,
    select_candidates,
    structural_fingerprint,
)
from modules.datagen.world.appspec import AppSpec


def candidates():
    return [
        StructuralCandidate(
            str(i), str(i), "runtime", str(i), fp, frozenset({cap}), difficulty, utility
        )
        for i, (fp, cap, difficulty, utility) in enumerate(
            [
                ("same", "lookup", "easy", 100),
                ("same", "lookup", "hard", 99),
                ("novel", "join", "medium", 1),
                ("bad", "join", "hard", 1000),
            ]
        )
    ]


def test_selection_uses_receipt_correctness_and_floors_before_novelty():
    rows = candidates()
    registry = {
        c.correctness_ref: receipt(c.subject_sha256, "correctness") for c in rows[:3]
    }
    policy = SelectionPolicy(2, {"join": 1}, {"easy": 1}, seed=5)
    result = select_candidates(rows, policy, resolve=registry.get)
    assert set(result["selected_ids"]) == {"0", "2"}
    assert result["rejected_unqualified"] == 1
    assert result["measured_student_effectiveness"]["status"] == "not_measured"
    registry["3"] = receipt("wrong_subject", "correctness")
    assert (
        select_candidates(rows, policy, resolve=registry.get)["selected_ids"]
        == result["selected_ids"]
    )
    assert (
        select_candidates(rows, replace(policy, size=1), resolve=registry.get)["status"]
        == "fail"
    )
    assert (
        select_candidates(
            rows, replace(policy, max_search_nodes=1), resolve=registry.get
        )["status"]
        == "unknown"
    )


def test_uniform_baseline_is_seeded_and_constrained():
    rows = candidates()[:3]
    registry = {
        c.correctness_ref: receipt(c.subject_sha256, "correctness") for c in rows
    }
    policy = SelectionPolicy(2, {"join": 1}, strategy="uniform", seed=19)
    a = select_candidates(rows, policy, resolve=registry.get)
    b = select_candidates(list(reversed(rows)), policy, resolve=registry.get)
    assert a == b
    assert "2" in a["selected_ids"]
    with pytest.raises(ValueError):
        select_candidates(
            rows, replace(policy, capability_floors={"join": -1}), resolve=registry.get
        )
