from collections import Counter

import pytest

from training_code import sft_core as C
from training_code import sft_sampler as S


def shares(m, idx, field):
    c = Counter(m[i][field] for i in idx)
    return {k: v / len(idx) for k, v in c.items()}


def test_replay_every_new_row_once_and_share_of_old_rows():
    m = replay_meta()
    s = S.ReplaySampler(m, replay_share=0.4, seed=1)
    e = s.epoch_indices(0)
    new = [i for i in e if m[i]["pool"] == "new"]
    assert sorted(new) == list(range(300))
    assert len(e) == len(s) == 500 and len(e) - len(new) == 200
    assert s.report["replay_share"] == 0.4 and s.report["epochs_to_replay_the_pool"] == 5.0


def test_replay_slices_rotate_without_repeating_until_the_pool_is_used_up():
    m = replay_meta()
    s = S.ReplaySampler(m, replay_share=0.4, seed=1)
    slices = [set(s.replay_indices(e)) for e in range(5)]
    assert all(len(x) == 200 for x in slices)
    assert sum(len(x) for x in slices) == len(set().union(*slices)) == 1000
    again = s.replay_indices(5)
    assert set(again) <= set().union(*slices) and again != s.replay_indices(0)
    wrap = S.ReplaySampler(m, replay_share=0.4, seed=1)
    assert len(wrap.replay_indices(4)) == 200


def test_replay_rows_are_interleaved_with_new_rows():
    m = replay_meta()
    e = S.ReplaySampler(m, replay_share=0.4, seed=2).epoch_indices(1)
    for a in range(0, len(e) - 8, 8):
        k = sum(m[i]["pool"] == "replay" for i in e[a:a + 8])
        assert 2 <= k <= 4, (a, k)


def test_replay_order_depends_on_seed_and_epoch_only():
    m = replay_meta()
    a, b = S.ReplaySampler(m, replay_share=0.4, seed=7), S.ReplaySampler(m, replay_share=0.4, seed=7)
    for e in (0, 1, 2):
        a.epoch_indices(e)
    assert a.epoch_indices(3) == b.epoch_indices(3)
    assert b.epoch_indices(3) != b.epoch_indices(2)
    assert S.ReplaySampler(m, replay_share=0.4, seed=8).epoch_indices(3) != b.epoch_indices(3)
    b.set_epoch(2)
    assert list(b) == a.epoch_indices(2)
