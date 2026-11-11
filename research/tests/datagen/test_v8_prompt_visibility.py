import copy
import json
from types import SimpleNamespace

import pytest

from modules.datagen.checks.teacher import (
    GoldCall,
    TeacherSelectionReference,
    grade_teacher_response,
    validate_teacher_prompt,
)
from modules.datagen.agents.prompts.rules import THINKING_HINT_V8_4
from modules.datagen.agents.prompts.packs import PackExclusions, compose_prompt_pack
from modules.datagen.agents.prompts.packs.visibility import attach_prompt_pack


def test_same_gate_vector_with_and_without_custom_instructions():
    tools, original, rendered, ref, response = fixture()
    control = ref.model_copy(update={"prompt_attachment": None})
    baseline = grade_teacher_response(
        tools=tools, messages=original, reference=control, parsed_output=response
    )
    candidate = grade_teacher_response(
        tools=tools, messages=rendered, reference=ref, parsed_output=response
    )
    assert baseline.passed, baseline
    assert baseline == candidate
    assert (
        validate_teacher_prompt(
            tools=tools, messages=rendered, reference=ref, live=True
        )
        == original
    )
