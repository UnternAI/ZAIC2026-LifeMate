import argparse
import json
from decimal import Decimal

import pytest
from pydantic import ValidationError

from lmgen import cli, ids
from lmgen.config import load_config, recipe_identity
from lmgen.ledger.db import Ledger
from lmgen.paths import CONFIGS, REPO, run_dir
from lmgen.schemas import gen, persist, work


def test_config_hash_and_recipe_identity_change_with_config():
    a, b = load_config(), load_config(overrides={"gates": {"tvd_max": 0.04}})
    assert a.config_hash() != b.config_hash()
    ra, rb = recipe_identity(a), recipe_identity(b)
    assert ra.digest() == recipe_identity(a).digest() != rb.digest()
    assert ra.vendor_pins_hash and ra.seed == 16 and ra.tokenizer_hash == "unset"


def test_cli_registers_every_command():
    from lmgen.commands import COMMANDS

    sub = next(a for a in cli.build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    assert set(sub.choices) == {n.replace("_", "-") for n in COMMANDS}
    with pytest.raises(SystemExit):
        cli.main(["ghost-cmd"])
