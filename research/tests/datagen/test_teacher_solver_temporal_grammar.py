from __future__ import annotations

import re
from pathlib import Path

from modules.agent.v75.temporal_ir import resolve


def test_every_correct_bracket_resolves():
    good, _ = _brackets()
    unresolved = [expr for expr in good if resolve(expr) is None]
    assert unresolved == []


def test_every_wrong_bracket_is_rejected_by_the_resolver():
    _, bad = _brackets()
    accepted = [expr for expr in bad if resolve(expr) is not None]
    assert accepted == []
