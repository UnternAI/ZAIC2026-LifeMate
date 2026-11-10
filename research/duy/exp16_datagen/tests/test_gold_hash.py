from pathlib import Path

import pytest

from wp4_toy import runtime

from common.env import load_samples
from common.scoring import gold_hash
from lmgen.cases.base import train_gold, train_catalog
from lmgen.paths import EXP, REPO

N = 20


def _ids(path: Path) -> set[str]:
    return {line.strip() for line in path.read_text().splitlines() if line.strip()} if path.is_file() else set()


def test_train_gold_hash_is_the_scorer_gold_hash():
    rt = runtime()
    allowed = _allowed()
    samples = allowed[::max(1, len(allowed) // N)][:N]
    assert len(samples) == N
    naive_differs = 0
    for s in samples:
        gold = train_gold(s, train_catalog(rt, s["context"]["installed_apps"]))
        assert gold.final_hash == gold_hash("train", s), s["id"]
        naive_differs += rt.state_hash(s["label"]["final_state"]) != gold.final_hash
    assert naive_differs > 0


def test_train_env_has_no_state_accessor():
    env = runtime().train_env(_allowed()[0]["id"])
    assert isinstance(env.get_state_hash(), str)
    with pytest.raises(AttributeError):
        env.get_state()
