import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from modules.datagen.runtime.configuration import Config, load_config, recipe_identity
from modules.datagen.sources.authored.check import check_context
from modules.datagen.sources.authored.pack import AuthoredPack
from modules.datagen.sources.authored.source import AuthoredFamiliesSource
from modules.datagen.sources.base import case_asr_gates
from tests.datagen.authored_fixture import authored_config, edit_json, write_pack
from tests.datagen.test_authored_source import LossyNoise


def test_source_bound_seed_offset_applies_to_initial_and_recovery_draws(tmp_path):
    from modules.datagen.sources.synthetic.apps import SEED_OFFSET_STEP

    root = write_pack(tmp_path / 'pack', 'tseed', stage='scenarios')
    cfg = noise_config(root)
    shifted = cfg.model_copy(update={'asr': cfg.asr.model_copy(update={'seed_offset': 2})})
    draws = []
    for i, config in enumerate((cfg, shifted)):
        src, ctx, row = source(tmp_path / str(i), root, config)
        (case,) = asyncio.run(src.author(row, ctx))
        assert case_asr_gates(case, 'asr', ctx.blobs)['ASR_SURVIVAL'].status == 'pass'
        draws.append(ctx.asr['noise'].seeds)
    assert len(draws[0]) == len(draws[1]) == 3
    assert [right - left for left, right in zip(*draws)] == [2 * SEED_OFFSET_STEP] * 3
