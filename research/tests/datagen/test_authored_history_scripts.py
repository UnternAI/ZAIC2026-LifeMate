import copy
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))


plan = _module("authored_history_plan")
lint = _module("authored_history_lint")


def test_largest_remainder_follows_the_histogram():
    got = plan.largest_remainder(Counter({1: 50, 2: 30, 10: 20}), 10)
    assert got == [10, 10, 2, 2, 2, 1, 1, 1, 1, 1]
    assert Counter(plan.largest_remainder(Counter({1: 1, 2: 1, 3: 1}), 4)).total() == 4


def test_trim_shifts_steps_back(tmp_path):
    history = base_flow()["blueprint"]["history"]
    plan.shift_steps(history, 3)
    assert history[1]["tool_calls"][1]["args"]["showtime"]["step"] == 3
    plan.shift_steps(history, -3)
    assert history == base_flow()["blueprint"]["history"]
