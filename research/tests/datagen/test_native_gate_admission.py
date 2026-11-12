from modules.datagen.checks.episode.registry import verdict
from modules.datagen.contracts.native import ArtifactRef, GateResult, canonical_hash


def test_empty_or_duplicate_critical_roster_is_unknown():
    for required in ((), ("EXECUTION", "EXECUTION")):
        assert verdict([], required)[:2] == ("rejected", "unknown")


def test_missing_or_duplicate_gate_cannot_pass():
    assert verdict([], ("EXECUTION",))[:2] == ("rejected", "unknown")
    assert verdict([gate(), gate()], ("EXECUTION",))[:2] == ("rejected", "unknown")


def test_constructed_pass_without_evidence_cannot_bypass_model_validation():
    forged = gate().model_copy(update={"evidence_refs": ()})
    assert verdict([forged], ("EXECUTION",))[:2] == ("rejected", "unknown")


def test_deterministic_failure_survives_any_number_of_passing_reviewers():
    result = verdict(
        [gate(status="fail"), gate("REVIEW_A"), gate("REVIEW_B")],
        ("EXECUTION", "REVIEW_A", "REVIEW_B"),
    )
    assert result[:2] == ("rejected", "fail")
    assert verdict([gate()], ("EXECUTION",)) == ("accepted", None, [])
