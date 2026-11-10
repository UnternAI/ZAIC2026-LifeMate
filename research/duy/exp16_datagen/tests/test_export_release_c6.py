import argparse

import pytest

from _engine_fakes import act_case
from lmgen.asr.base import AsrCacheMiss, make_render
from lmgen.cases.base import Rejection
from lmgen.cases.c6_asr import asr_variant
from lmgen.config import load_config
from lmgen.export.release import Candidate, select_c2, slot_shares
from _harness_fakes import need_pins


def cands(n_per_cell: dict[str, int], family: str | None = None) -> list[Candidate]:
    out = []
    for cell, n in n_per_cell.items():
        out += [Candidate(f"{cell}-{i}", cell.split(".")[0], cell, family or f"{cell}-{i // 3}") for i in range(n)]
    return out


def test_select_c2_follows_declared_mix_cells_and_cap():
    cfg = load_config()
    shares = slot_shares(cfg.cases.c2)
    assert shares == pytest.approx({"act": 0.57, "read_only": 0.08, "ask": 0.14, "empty": 0.07})
    pool = cands({"act.a": 120, "act.b": 60, "read_only.c": 30, "ask.d": 50, "empty.e": 40})
    chosen = select_c2(pool, shares, cap=40, seed=1)
    assert chosen == select_c2(list(reversed(pool)), shares, cap=40, seed=1)
    by = {b: sum(p.startswith(b) for p in chosen) for b in shares}
    total = sum(by.values())

    assert total == pytest.approx(180 / (0.57 / 0.86), abs=3)
    assert {b: by[b] / total for b in shares} == pytest.approx({b: s / 0.86 for b, s in shares.items()}, abs=0.03)
    a, b = sum(p.startswith("act.a") for p in chosen), sum(p.startswith("act.b") for p in chosen)
    assert a == pytest.approx(2 * b, abs=2)
    assert select_c2(pool, shares, cap=40, seed=2) != chosen
    capped = select_c2(cands({"act.a": 30, "read_only.c": 5, "ask.d": 5, "empty.e": 5}, family="one"), shares, 2, 1)
    assert len(capped) <= 2
    assert select_c2([], shares, 40, 1) == []
    assert select_c2(cands({"act.a": 10}), shares, 40, 1) == []
