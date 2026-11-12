from collections import Counter
from types import SimpleNamespace as NS

from modules.datagen.sources.curriculum.cells import quota_table
from modules.datagen.sources.synthetic.apps import ambiguity_issue


def test_ambiguous_ref_cells_have_no_history_and_marginals_are_kept():
    table = quota_table(_cfg(11))
    refs = [c for c in table if c.ask_kind == "ambiguous_ref"]
    assert refs and all(c.history == "none" for c in refs)
    hist = Counter()
    beh = Counter()
    for c, n in table.items():
        hist[c.history] += n
        beh[c.behaviour] += n
    assert hist["none"] == 200 and hist["prior_task"] == 80 and hist["self_correction"] == 40
    flat = Counter()
    for c, n in quota_table(_cfg(11, no_history=True)).items():
        flat[c.behaviour] += n
    assert beh == flat


def test_plan_is_deterministic_for_a_seed():
    assert quota_table(_cfg(5)) == quota_table(_cfg(5))
