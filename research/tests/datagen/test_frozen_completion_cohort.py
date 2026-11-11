import json
import sqlite3
from contextlib import closing

import pytest


from modules.datagen.sources.synthetic.completion import CompletionBoundarySource
from modules.datagen.sources.frozen import FrozenCompletionCohort


def test_completion_replay_preserves_the_source_preflight_gates():
    assert (
        FrozenCompletionCohort.external_gates is CompletionBoundarySource.external_gates
    )
