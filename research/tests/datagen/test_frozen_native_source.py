from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from modules.datagen.sources.asr.base import render_block
from modules.datagen.sources.asr.evidence import NativeHypothesis, RecordedAsrEvidence
from modules.datagen.sources.frozen_native import (
    FrozenNativeCohort,
    FrozenNativeManifest,
)


def config():
    return SimpleNamespace(
        cases=SimpleNamespace(c1=SimpleNamespace(student_hardness=None))
    )


def test_excluded_source_is_blocked_before_plan_creation(tmp_path):
    path, _ = write_cohort(tmp_path)
    source = FrozenNativeCohort(config(), path)
    ctx = SimpleNamespace(
        splits=SimpleNamespace(allowed_ids={"allowed_a"}),
        asr={},
        recipe=SimpleNamespace(digest=lambda: "recipe"),
    )
    with pytest.raises(ValueError, match="excluded"):
        source.plan(ctx, None)
    assert ctx.asr == {}
