from __future__ import annotations

import inspect
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO)]

import gen
from modules.datagen.gate_ask import ask_shape_rejected


def test_two_required_params_pass_only_when_the_flag_is_on():
    required = {"item_id", "qty"}
    assert ask_shape_rejected(["item_id", "qty"], required, allow_multi=False) is True
    assert ask_shape_rejected(["item_id", "qty"], required, allow_multi=True) is False


def test_two_params_with_one_optional_fail_when_the_flag_is_on():
    assert ask_shape_rejected(["item_id", "note"], {"item_id"}, allow_multi=True) is True
    assert ask_shape_rejected(["item_id"], {"item_id"}, allow_multi=True) is False
    assert ask_shape_rejected(["item_id"], {"item_id"}, allow_multi=False) is False


def test_checker_defaults_off_and_calls_the_shared_rule():
    assert Path(inspect.getfile(gen.ask_shape_rejected)).resolve() == Path(inspect.getfile(ask_shape_rejected)).resolve()
    signature = inspect.signature(gen.Checker.__init__).parameters
    assert signature["allow_multi_ask"].default is False
    assert signature["ask_all_required"].default is False
    source = inspect.getsource(gen.Checker._ask_rejected)
    assert "underivable_target" in source
    assert "ask_shape_rejected" in source
    assert "ask_all_required=self.ask_all_required" in source
    assert "_ask_rejected" in inspect.getsource(gen.Checker.check)


def test_all_required_names_pass_only_when_that_flag_is_on():
    required = {"item_id", "qty"}
    assert ask_shape_rejected(["item_id", "qty"], required, ask_all_required=False) is True
    assert ask_shape_rejected(["item_id", "qty"], required, ask_all_required=True) is False
    assert ask_shape_rejected(["qty", "item_id"], required, ask_all_required=True) is False
    assert ask_shape_rejected(["item_id"], required, ask_all_required=True) is True
    assert ask_shape_rejected(["item_id", "qty", "item_id"], required, ask_all_required=True) is True
    assert ask_shape_rejected(["item_id", "note"], {"item_id"}, ask_all_required=True) is True
    assert ask_shape_rejected([], required, ask_all_required=True) is True
