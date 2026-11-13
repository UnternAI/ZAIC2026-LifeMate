from copy import deepcopy

import pytest

from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.native_episode import (
    NativeEpisodeProfileAssignment,
    NativeEpisodeRunPlan,
)
from modules.datagen.runtime.profiles import RoleModelProfile, RoleModelRegistry
from modules.datagen.runtime.storage.ledger import Ledger, RecipeMismatch
from tests.datagen.test_native_episode_runtime import native_fixture
from tests.datagen.test_profiles import registry
from tests.datagen.test_registry_ledger import options
from tests.datagen.test_registry_versions import plan


def test_student_scope_opens_only_full_native_diagnostic(tmp_path):
    scoped, run = student_fixture()
    with pytest.raises(RecipeMismatch, match="NativeEpisodeRunPlan"):
        Ledger(tmp_path / "nonnative", plan(scoped), **options(scoped))
    with Ledger(tmp_path / "native", run, **options(scoped)) as ledger:
        assert ledger.registry == scoped
        assert not ledger.dispatches()
