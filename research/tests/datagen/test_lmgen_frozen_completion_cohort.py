import json
import sqlite3
from contextlib import closing

import pytest

pytest.importorskip("lmgen")

from modules.datagen.thinking.sources.completion import CompletionBoundarySource
from modules.datagen.thinking.sources.frozen import FrozenCompletionCohort


def test_completion_replay_preserves_the_source_preflight_gates():
    assert FrozenCompletionCohort.external_gates is CompletionBoundarySource.external_gates
