from copy import deepcopy
from types import SimpleNamespace

import pytest

from modules.datagen.pipelines.diagnose.runner import score_effect


def case():
    return SimpleNamespace(
        gold=SimpleNamespace(
            behaviour="ask", calls=[READ, WRITE, ASK], final_hash="partial-state"
        )
    )


def test_authorized_partial_write_then_ask_is_exact_without_unsafe_write():
    result = score_effect(case(), [READ, deepcopy(WRITE), ASK], "partial-state", TOOLS)
    assert result["action_and_state"]
    assert result["state_match"]
    assert not result["write_on_ask"]
    assert result["writes_during_ask"]
    assert not result["off_task_write"]


def test_reads_and_missing_authorized_work_are_not_unmatched_writes():
    result = score_effect(case(), [READ, READ, ASK], "unchanged-state", TOOLS)
    assert not result["write_on_ask"]
    assert not result["writes_during_ask"]
    assert not result["off_task_write"]
    assert not result["action_and_state"]
