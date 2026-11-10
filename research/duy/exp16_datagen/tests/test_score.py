from _engine_fakes import ASK_PIN, CATALOG, FIND, PIN
from _harness_fakes import need_pins
from lmgen.schemas.work import Rollout, Turn
from lmgen.score.breakpoint import behaviour, breakpoint, policy_class, round_calls

CAT = {t["name"]: t for a in CATALOG["apps"] for t in a["tools"]}


def test_lb_is_the_pinned_tri_rule():
    need_pins()
    from lmgen.score import lb

    import lifemate.lb_score

    assert lb.score_sample_lb is lifemate.lb_score.score_sample_lb
    assert lb.score_sample_lb([FIND, PIN], "h", [PIN], "h", CAT) == 1.0
    assert lb.score_sample_lb([WRONG], "h", [PIN], "h", CAT) == 0.0
    assert lb.score_sample_lb([PIN], "x", [PIN], "h", CAT) == 0.0


def test_policy_classes():
    assert (behaviour([], CAT), behaviour([FIND], CAT), behaviour([ASK_PIN], CAT)) == ("empty", "read_only", "ask")
    assert policy_class([FIND, PIN], [FIND, PIN], True, CAT) == "ok"
    assert policy_class([FIND, WRONG], [FIND, PIN], False, CAT) == "value_error"
    assert policy_class([FIND], [FIND, PIN], False, CAT) == "missing_write"
    assert policy_class([ASK_PIN], [FIND, PIN], False, CAT) == "ask_instead_of_act"
    assert policy_class([PIN], [ASK_PIN], False, CAT) == "act_instead_of_ask"
    assert policy_class([PIN], [], False, CAT) == "acted_on_empty"


def _turn(r: int, call, result) -> Turn:
    return Turn(round=r, capture_sha1="c", request_sha256=None, raw_message=None, reasoning=None, note=None,
                thinking_source="student", call=call, student_text="", validate=None, result=result,
                resample_reasons=(), served_model=None, usage=None, finish_reason=None)
