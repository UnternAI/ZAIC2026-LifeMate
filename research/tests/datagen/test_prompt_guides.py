import pytest
from modules.datagen.agents.prompts.packs.guides import (
    detailed_guide,
    guide_manifest,
    GUIDE_VERSION,
)


def test_role_and_skill_coverage_has_substantive_bounded_sections():
    manifest = guide_manifest()
    roles = [row for row in manifest["files"] if row["kind"] == "role"]
    skills = [row for row in manifest["files"] if row["kind"] == "skill"]
    assert len(roles) == 8 and len(skills) == 9
    assert all(190 <= row["word_count"] <= 500 for row in roles)
    assert all(100 <= row["word_count"] <= 250 for row in skills)
    shared = next(row for row in manifest["files"] if row["kind"] == "shared")
    assert 230 <= shared["word_count"] <= 300
    for row in roles:
        lane = "enrich" if row["name"] == "enrich_thinker" else "synthesize"
        text = detailed_guide(row["name"], lane, ())
        assert row["heading"] in text
