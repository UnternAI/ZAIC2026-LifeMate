import copy
import json

import pytest

from modules.datagen.agents.prompts.packs import PackExclusions, compose_prompt_pack
from modules.datagen.agents.prompts.packs.visibility import (
    PACK_MARKER,
    attach_prompt_pack,
    checker_public_prefix,
    verify_prompt_attachment,
)


def test_attachment_preserves_original_prefix_and_excludes_illustrations_from_checker():
    messages, tools, binding = inputs()
    original = copy.deepcopy(messages)
    rendered, attachment = attach_prompt_pack(messages, tools, binding)
    assert messages == original
    assert rendered[0]["content"] == messages[0]["content"] + PACK_MARKER + binding.text
    assert rendered[1:] == messages[1:]
    assert checker_public_prefix(rendered, tools, attachment) == original
    assert verify_prompt_attachment(rendered, tools, attachment) is None
    assert "illustration-" not in json.dumps(
        checker_public_prefix(rendered, tools, attachment)
    )
