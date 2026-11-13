import collections

from modules.datagen.checks.thinking import language as L
from modules.datagen.sft.build import mask_thinking_not_english, validate


def row(thinking, rid="r"):
    return {"id": rid, "segments": [[PROMPT, 0], [thinking + "\n</think>" + ACTION, 1]]}


def test_length_cap_is_per_step_kind():
    caps = L.ENGLISH_MAX_CHARS_BY_KIND
    assert caps["ask"] > L.ENGLISH_MAX_CHARS > caps["call"]
    assert set(caps) == {"call", "ask", "stop", "no_call"}
