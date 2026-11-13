from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from modules.datagen.sources.authored import feedback
from modules.datagen.sources.authored.feedback import STAGES
from tests.datagen.test_split_export import APP
from tests.datagen.test_split_export import FAMILY
from tests.datagen.test_split_export import RunBuilder
from tests.datagen.test_split_export import cfg
from tests.datagen.test_split_export import rt
from tests.datagen.test_split_export import standard_run


def fail(stage: str, gate: str, code: str = "x") -> dict:
    return {"stage": stage, "gate": gate, "code": code, "raw": f"{gate}:{code}"}


def ok(**kw) -> dict:
    return row(disposition="accepted", slot_disposition="accepted", failures=[], cause=None, cause_rule=None, **kw)


def test_both_tracks_failing_off_gold_is_not_an_asr_problem():
    text = row(cause="suspect_gold", cause_rule="attempts_agree:n=2", diff_kinds=["free_text"])
    asr = row(track="asr", cause="suspect_gold", cause_rule="attempts_agree:n=2", diff_kinds=["free_text"])
    assert feedback.route(asr, text)[0] == "flows"


def condition(rows, name):
    return next(c for c in feedback.tripwire(rows)["conditions"] if c["name"] == name)


def test_tripwire_multi_app_slot_threshold():
    assert condition(units(1, 4, multi_app=True), "multi_app_slot_acceptance")["value"] == 0.2
    assert condition(units(1, 4, multi_app=True), "multi_app_slot_acceptance")["tripped"] is False
    mixed = units(1, 5, "m", multi_app=True) + units(3, 0, "s")
    assert condition(mixed, "multi_app_slot_acceptance")["of"] == 6
    assert condition(mixed, "multi_app_slot_acceptance")["tripped"] is True


def test_tripwire_without_data_never_trips():
    trip = feedback.tripwire([])
    assert trip["stop"] is False and all(c["value"] is None for c in trip["conditions"])
