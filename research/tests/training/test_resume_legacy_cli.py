import ast
from pathlib import Path

import pytest

from training_code import sft_core as C


def test_missing_weighted_fingerprint_requires_the_explicit_override():
    with pytest.raises(SystemExit, match="force-resume"):
        resume_gate("weighted")


def test_missing_weighted_fingerprint_can_be_overridden_explicitly():
    assert resume_gate("weighted", force=True)


def test_existing_weighted_fingerprint_without_draw_version_is_also_blocked():
    with pytest.raises(SystemExit, match="force-resume"):
        resume_gate("weighted", saved={})
