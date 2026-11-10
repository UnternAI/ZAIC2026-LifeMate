import json
import os
import re
from pathlib import Path

import pytest
import yaml

from lmgen.card_review import review_cards, train_apps_from_catalog

DOMAINS = Path(__file__).resolve().parent.parent / "configs" / "domains.yaml"


def _by_id(decisions):
    return {item.card_id: item for item in decisions}


def test_loaded_card_ids_are_not_train_app_ids():
    from lmgen.cases.c2_synth import load_cards

    train_ids = {app.id for app in _apps()}
    assert not {c.id for c in load_cards()} & train_ids
