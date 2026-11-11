import dataclasses
import hashlib

import pytest

from modules.datagen.agents.prompts.insights import INSIGHTS; from modules.datagen.agents.prompts.insights import InsightRole; from modules.datagen.agents.prompts.insights import compile_prompt
from modules.datagen.contracts.thinking import ActionStage; from modules.datagen.contracts.thinking import ThinkingTask


def test_compiler_is_deterministic_and_audit_is_separate():
    first = compile_prompt(InsightRole.SOLVER, task=ThinkingTask.SINGLE_OR_BULK)
    assert first == compile_prompt(InsightRole.SOLVER, task=ThinkingTask.SINGLE_OR_BULK)
    assert first.sha256 == hashlib.sha256(first.text.encode()).hexdigest()
    assert first.audit and first.used_ids
    for insight in INSIGHTS:
        for source in insight.sources:
            assert source.path not in first.text
            assert source.commit not in first.text
    assert len(first.text.split()) <= 900
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.text = 'changed'


def test_structured_role_contract_names_json_explicitly():
    for role in (InsightRole.VETTER, InsightRole.COMPLETION, InsightRole.LOOKUP):
        assert 'JSON' in compile_prompt(role).text
    from modules.datagen.agents.skills.identity import PROMPT
    from modules.datagen.contracts.thinking import PromptVariant
    assert 'JSON' in PROMPT.vetting_instruction(variant=PromptVariant.EXPERT)
