from collections import Counter
from types import SimpleNamespace as NS

from modules.datagen.sources.curriculum.blueprint import Blueprint, _Executor, read_is_empty
from modules.datagen.sources.curriculum.cells import (
    DEFAULT_NOT_FOUND_ASK_SHARE,
    Cell,
    describe,
    quota_table,
)


def test_not_found_share_is_taken_from_the_configured_ask_kinds_and_only_reads_before_the_ask():
    table = quota_table(_cfg({"missing_value": 0.4, "ambiguous_ref": 0.4, "not_found": 0.2}))
    asks = Counter()
    for cell, n in table.items():
        if cell.behaviour == "ask":
            asks[cell.ask_kind] += n
            if cell.ask_kind == "not_found":
                assert cell.reads_before_write >= 1 and cell.writes == 0
    assert abs(asks["not_found"] - 0.2 * sum(asks.values())) <= 1


def test_planning_is_deterministic():
    cfg = _cfg({"missing_value": 0.4, "ambiguous_ref": 0.4, "not_found": 0.2})
    a, b = quota_table(cfg), quota_table(cfg)
    assert [(c.key(), n) for c, n in a.items()] == [(c.key(), n) for c, n in b.items()]


def _executor(kind="not_found", bp=None):
    ex = _Executor.__new__(_Executor)
    ex.bp, ex.tools, ex.world, ex.issues = bp or _bp(), TOOLS, WORLD, []
    ex.cell = Cell("ask", 1, 0, frozenset(), frozenset(), "none", False, ask_kind=kind)
    ex._history_log = []
    return ex


def _codes(ex):
    return [i.code for i in ex.issues]


def test_not_found_ask_passes_when_the_last_read_returned_nothing():
    ex = _executor()
    ex._ask([{"ok": True, "bookings": []}])
    assert _codes(ex) == []


def _nf_cell(kind="not_found"):
    return Cell("ask", 1, 0, frozenset(), frozenset(), "none", False, ask_kind=kind)


def test_not_found_has_no_act_twin_but_other_asks_do():
    from modules.datagen.sources.synthetic.apps import SynthApps

    source = SynthApps(cfg=_cfg({}), cards=[])
    assert not source.has_act_twin(_nf_cell())
    assert source.has_act_twin(_nf_cell("missing_value"))
    assert not SynthApps(cfg=_cfg({}, twins="independent"), cards=[]).has_act_twin(_nf_cell("missing_value"))
