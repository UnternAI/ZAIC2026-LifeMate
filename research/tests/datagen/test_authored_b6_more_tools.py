from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from modules.datagen.sources.authored import known
from modules.datagen.sources.authored import tables
from modules.datagen.sources.authored import topup
from modules.datagen.sources.authored import translation
from modules.datagen.sources.authored.pack import AuthoredPack
from modules.datagen.sources.authored.pack import FamilyDoc
from tests.datagen import test_authored_topup_b6 as base
from tests.datagen.authored_fixture import _f
from tests.datagen.authored_fixture import _req
from tests.datagen.authored_fixture import edit_json
from tests.datagen.authored_fixture import write_json

R, U, TC, K = base.R, base.U, base.TC, base.K
DRAFT, ITEM, SMS, NOTE, REMIND, ALARM = base.DRAFT, base.ITEM, base.SMS, base.NOTE, base.REMIND, base.ALARM
PREFIX = "tsixx"

STARTS = "classes.0.starts_at"


def english_flow(text: str = EN_TEXT, must_say: list | None = None, said: str | None = SAID, **kw) -> dict:
    return draft_flow(body=E(text, said), must_say=must_say if must_say is not None else list(EN_MUST_SAY), **kw)


def test_train_aggregates_and_empty_state_proofs_are_reproducible():
    from scripts.authored_b6_train_evidence import evidence

    report = evidence()
    assert report["stats"] == {name: known.T_TOOLS[name].train for name in (DRAFT, ITEM)}
    for name, proof in report["empty_state_proof"].items():
        assert proof["schema_ok"] and proof["executed"] and proof["hash_changed"], name
        assert proof["before"] != proof["after"]
    assert report["empty_state_proof"][DRAFT]["hashed_row_keys"] == {"drafts": ["cc", "id", "to"]}
    assert report["empty_state_proof"][ITEM]["hashed_row_keys"] == {"items": ["checked", "id", "quantity"]}


def test_the_two_new_tools_follow_the_train_catalog_and_hold_what_the_labels_do():
    assert known.catalog_issues() == [] and {DRAFT, ITEM} <= set(known.T_TOOLS)
    draft, item = known.T_TOOLS[DRAFT], known.T_TOOLS[ITEM]
    assert (draft.collection, item.collection) == ("drafts", "items") and (known.t_app(DRAFT), known.t_app(ITEM)) == ("email", "shopping_list")
    assert known.required(DRAFT) == {"to", "subject", "body"} and known.required(ITEM) == {"name"}
    assert draft.forbidden == ("cc",) and set(draft.params) == {"to", "subject", "body"} and set(item.params) == {"name", "quantity"}

    assert draft.train["sends"] == {"to": 24, "subject": 24, "body": 24, "cc": 0} and draft.train["calls"] == 24
    assert item.train["sends"] == {"name": 13, "quantity": 11} and item.train["quantity_above_one"] == 5 and item.params["quantity"].default == 1
    assert [(t, p) for t, p in known.MESSAGE_TEXTS if t == DRAFT] == [(DRAFT, "body")] and known.text_role(DRAFT, "subject") == "action" and known.text_role(ITEM, "name") == "action"

    assert known.REF_KINDS[known.EMAIL] == ("result",) and known.KIND_TYPE[known.EMAIL] == "array"
    gen = known.tool_gens()[DRAFT]
    assert {p.name: (p.type, p.items_type, p.required) for p in gen.params} == {"to": ("array", "string", True), "subject": ("string", None, True), "body": ("string", None, True)}
    assert next(p for p in known.tool_gens()[ITEM].params if p.name == "quantity").minimum == 1


plan_script = base.plan_script
