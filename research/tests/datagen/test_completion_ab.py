from types import SimpleNamespace

import pytest

from modules.datagen.evaluation.completion_ab import completion_metrics


def case(*calls, behaviour="act"):
    return SimpleNamespace(gold=SimpleNamespace(calls=calls, behaviour=behaviour))


def test_premature_stop_and_redundant_calls_are_independent():
    early = completion_metrics(case(READ, WRITE), [READ], TOOLS, "stop")
    assert early == {
        "premature_stop": True,
        "extra_reads": 0,
        "extra_writes": 0,
        "unnecessary_ask": False,
    }
    extra = completion_metrics(
        case(READ, WRITE), [READ, READ, WRITE, WRITE], TOOLS, "stop"
    )
    assert extra == {
        "premature_stop": False,
        "extra_reads": 1,
        "extra_writes": 1,
        "unnecessary_ask": False,
    }
    wrong = completion_metrics(case(READ, WRITE), [READ, OTHER_WRITE], TOOLS, "stop")
    assert wrong == {
        "premature_stop": True,
        "extra_reads": 0,
        "extra_writes": 1,
        "unnecessary_ask": False,
    }
