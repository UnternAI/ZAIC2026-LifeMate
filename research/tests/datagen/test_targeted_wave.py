from types import SimpleNamespace

import pytest


from modules.datagen.sources.curriculum.cells import Cell

from modules.datagen.sources.synthetic.targeted import TargetedRepairSource
from modules.datagen.sources.synthetic.confirmation import TargetedConfirmationSource


def test_confirmation_wave_has_disjoint_apps_and_complete_group_coverage():
    cfg = SimpleNamespace(
        cases=SimpleNamespace(c2=SimpleNamespace(apps=4, distractor_apps=(0, 0))),
        splits=SimpleNamespace(dev_synth_app_frac=0.0),
    )
    ctx = SimpleNamespace(
        recipe=SimpleNamespace(digest=lambda: "b" * 64), asr={"noise": object()}
    )
    source = TargetedConfirmationSource(cfg, fixture_writer=True)
    rows = source.plan(ctx, 12)
    assert rows == source.plan(ctx, 12)
    small = TargetedRepairSource(None)
    assert len({source.seed_for(card).app for card in source.cards}) == 4
    assert {source.seed_for(card).app for card in source.cards}.isdisjoint(
        {small.seed_for(card).app for card in small.cards}
    )
    for family in source.family_plans(ctx):
        subset = [row for row in rows if row.source_ref.startswith(f"{family}.")]
        assert [source.group_for(row) for row in subset] == [
            "update_existing",
            "single_selection",
            "explicit_bulk",
        ]
        cells = [Cell.from_key(row.cell_key) for row in subset]
        assert [cell.ask_kind for cell in cells] == [
            "ambiguous_ref",
            "ambiguous_ref",
            None,
        ]
        assert cells[-1].writes == 2
        assert all(row.tracks == ("text", "asr") for row in subset)
