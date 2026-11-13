from types import SimpleNamespace

from modules.datagen.agents.native import review as R
from modules.datagen.checks.episode import registry
from modules.datagen.contracts.episodes.gen import ReviewVerdictGen
from modules.datagen.sources.authored import feedback

ALL_TRUE = dict(
    request_realistic=True, calls_necessary=True, request_fulfilled=True, values_grounded=True,
    single_reading=True, results_coherent=True,
)


def test_all_four_judgements_true_passes_and_each_false_one_gives_its_reason_code():
    assert R.judge(ReviewVerdictGen(**ALL_TRUE)) == ("pass", [])
    verdict = ReviewVerdictGen(**{**ALL_TRUE, "calls_necessary": False, "values_grounded": False}, reasons=("x", "y"))
    assert R.judge(verdict) == ("fail", ["unneeded_call", "ungrounded_value"])
    assert set(R.REASONS) == set(ReviewVerdictGen.model_fields) - {"reasons"}


def test_review_counts_only_when_a_result_was_handed_in():
    name, (behaviours, applies) = "REVIEW", registry.CONDITIONAL["REVIEW"]
    assert set(behaviours) == set(registry.BEHAVIOURS)
    assert applies(None, None, SimpleNamespace(external={name: object()}))
    assert not applies(None, None, SimpleNamespace(external={}))
    assert "REVIEW" not in registry.GATES


def test_a_required_review_that_did_not_run_blocks_the_unit():
    disposition, kind, reasons = registry.verdict([], ("REVIEW",))
    assert (disposition, kind, reasons) == ("rejected", "unknown", ["REVIEW:not_run"])


def test_review_failures_go_back_to_the_stage_that_can_fix_them(monkeypatch):
    monkeypatch.setattr(feedback, "decided", lambda row: True)
    monkeypatch.setattr(feedback, "pair_only", lambda row: False)
    assert feedback.route(_row(["unrealistic_request"])) == ("scenarios", "review:unrealistic_request")
    stage, rule = feedback.route(_row(["unneeded_call", "unrealistic_request"]))
    assert stage == "flows" and rule == "review:unneeded_call,unrealistic_request"
    assert feedback.route(_row(["unfulfilled_or_wrong_stop"]))[0] == "flows"


def test_an_optional_free_text_argument_only_the_solver_sent_is_the_flows_to_decide(monkeypatch):
    monkeypatch.setattr(feedback, "decided", lambda row: True)
    monkeypatch.setattr(feedback, "pair_only", lambda row: False)
    unit = _unit("text", [("EXTRA_WRITE_ARGS", "extra_fuzzy_args:fixit.book_visit:job_name")], rule="outcome_mismatch_undecidable")
    assert feedback.route(unit) == ("flows", "optional_free_text:extra_fuzzy_args:fixit.book_visit:job_name")
