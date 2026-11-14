import asyncio
import json
import pytest

from modules.datagen.world.semantic_alias import (
    AliasBundleGen,
    bundle_issues,
    profile_map,
)


def test_alias_width_halves_after_three_429_and_grows_by_quarter():
    from scripts.c3_alias_table import AdaptiveWidth

    now = [0.0]
    width = AdaptiveWidth(40, clock=lambda: now[0])
    for _ in range(3):
        width.signal_429()
    assert width.cap == 20
    now[0] = 61.0
    width.enter()
    assert width.cap == 25
    width.leave()
