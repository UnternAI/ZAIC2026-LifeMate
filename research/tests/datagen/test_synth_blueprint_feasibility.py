from types import SimpleNamespace as NS

from modules.datagen.sources.curriculum.blueprint import Blueprint
from modules.datagen.sources.curriculum.calc import calc_value, fit_param_format, midnight_date, same_value
from modules.datagen.sources.curriculum.cells import Cell
from modules.datagen.sources.synthetic.apps import (
    fit_cell,
    free_text_datetime_issues,
)


def _spec(*params, kind="write"):
    return NS(tools=[NS(kind=kind, params=[NS(type=t, format=f) for t, f in params])])


def test_main_app_gaps_name_the_missing_write_param_kinds_in_vietnamese():
    from modules.datagen.world.appspec import main_app_param_gaps

    assert main_app_param_gaps(_spec(("string", "date"), ("integer", None))) == []
    both_missing = main_app_param_gaps(_spec(("string", None)))
    assert len(both_missing) == 2
    assert "date-time" in both_missing[0] and "write" in both_missing[0]
    assert "integer" in both_missing[1]

    only_read = NS(
        tools=[
            NS(kind="read", params=[NS(type="string", format="date"), NS(type="number", format=None)]),
            NS(kind="write", params=[NS(type="string", format="time")]),
        ]
    )
    gaps = main_app_param_gaps(only_read)
    assert len(gaps) == 1 and "integer" in gaps[0]


def test_only_the_main_app_is_checked_when_a_family_app_is_authored():
    from modules.datagen.sources.synthetic.apps import SynthApps

    source = SynthApps(cfg=None, cards=[])
    assert source._param_fit_issues(_spec(("string", None)), main=False) == []
    found = source._param_fit_issues(_spec(("string", None)), main=True)
    assert [i.code for i in found] == ["main_params", "main_params"]
    assert source._param_fit_issues(_spec(("string", "date"), ("number", None)), main=True) == []
