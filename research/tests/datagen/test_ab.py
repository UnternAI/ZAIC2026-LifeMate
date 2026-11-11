from modules.datagen.evaluation.enrichment_ab import (
    LookLedger,
    Policy,
    StepOutcome,
    compare,
    mcnemar_exact,
)


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert (
        round(mcnemar_exact(2, 15), 4) == 0.0023
    )
    assert mcnemar_exact(5, 7) > 0.5


def test_partial_candidate_cannot_win_on_only_seventeen_of_one_hundred_steps():
    ctrl = outcomes({str(i): i >= 15 for i in range(100)})
    cand = outcomes({str(i): i < 15 for i in range(17)})
    result = compare([ctrl], cand)
    assert result["verdict"] == "incomplete"
    assert len(result["coverage"]["candidate"]["missing"]) == 83
    assert result["p_mcnemar"] is None


def test_mismatched_kind_or_stratum_cannot_be_paired():
    for changed in ("kind", "stratum", "key"):
        ctrl = outcomes({"one": False})
        cand = outcomes({"one": True})
        setattr(cand["one"], changed, "different")
        result = compare([ctrl], cand)
        assert result["verdict"] == "incomplete" and result["metadata_mismatches"]


def test_unattempted_provider_error_is_unknown_not_a_failed_candidate():
    ctrl = outcomes({"one": True})
    cand = outcomes({"one": False}, attempts=0)
    result = compare([ctrl], cand)
    assert result["verdict"] == "incomplete"
    assert result["coverage"]["candidate"]["unattempted"] == ["one"]
    assert result["candidate_passed"] is None

    cand["one"].attempts = 1
    assert compare([ctrl], cand)["verdict"] == "tie"
