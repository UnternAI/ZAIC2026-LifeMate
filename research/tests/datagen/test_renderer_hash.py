from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from modules.datagen.models import canonical_hash
from modules.datagen.render import SOURCE_HASHES, RendererPin

ROOT = Path(__file__).resolve().parents[2]


def load_tests(loader, tests, pattern):
    from _funcsuite import functions_as_suite
    tests.addTests(functions_as_suite(sys.modules[__name__]))
    return tests


def test_source_hashes_match_the_live_files_and_the_pin_moved():
    for path, digest in SOURCE_HASHES.items():
        assert canonical_hash((ROOT / path).read_bytes()) == digest, path
    pin = RendererPin(ledger=None, tokenizer=SimpleNamespace(chat_template="pin-template"))
    assert pin.renderer_hash == RENDERER_HASH
    assert pin.renderer_hash != BASE_RENDERER_HASH
