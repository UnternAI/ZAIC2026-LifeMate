import asyncio

import pytest
from pydantic import ValidationError

import modules.datagen.sources.asr.authored as asr_authored
from modules.datagen.runtime.configuration import load_config
from modules.datagen.sources.authored.check import check_context
from modules.datagen.sources.authored.pack import AuthoredPack
from modules.datagen.sources.authored.source import AuthoredFamiliesSource
from modules.datagen.sources.synthetic.apps import SEED_OFFSET_STEP, speech_seed
from tests.datagen.authored_fixture import FakeAuthoredChannel, authored_config, write_pack
from tests.datagen.test_authored_source import Ledger, LossyNoise


def test_speech_seed_moves_by_one_prime_step_per_offset() -> None:
    assert speech_seed(10, "v", 0) == speech_seed(10, "v", 0, None) == speech_seed(10, "v", 0, 0) == 10
    assert speech_seed(10, "v", 2, 1) == 12 + SEED_OFFSET_STEP
    assert speech_seed(10, "t", 0, 2) == speech_seed(10, "t", 0) + 2 * SEED_OFFSET_STEP
    assert SEED_OFFSET_STEP > 8 * 7919 + 104_729


def test_knob_is_validated_and_left_out_of_the_dump_until_set() -> None:
    assert "seed_offset" not in load_config().asr.model_dump()
    with pytest.raises(ValidationError):
        load_config(overrides={"asr": {"seed_offset": -1}})


def test_an_offset_changes_the_speech_draw_and_nothing_of_the_case(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(asr_authored, "AuthoredChannel", FakeAuthoredChannel, raising=False)
    row0, case0, seeds0 = _author(tmp_path / "a", None)
    row1, case1, seeds1 = _author(tmp_path / "b", 1)
    assert (row0.plan_id, row0.seed) == (row1.plan_id, row1.seed)
    assert case0.case_id == case1.case_id
    assert (case0.gold, case0.env, case0.public.catalog, case0.public.context) == (
        case1.gold, case1.env, case1.public.catalog, case1.public.context)
    assert seeds0 == [row0.seed] and seeds1 == [row0.seed + SEED_OFFSET_STEP]
