import pytest


from modules.datagen.world.appspec import StyleKnobs

from modules.datagen.sources.synthetic.targeted import TargetedRepairSource


def test_frozen_seed_offers_creation_but_updates_the_existing_dossier():
    source = TargetedRepairSource(None)
    seed = source.seed_for(source.cards[0])
    blueprint = seed.blueprint("update_existing")
    assert [call.tool for call in blueprint.calls] == [
        f"{seed.app}.{seed.search}",
        f"{seed.app}.{seed.move}",
    ]
    assert blueprint.calls[1].args[seed.record_id].kind == "result"
    assert blueprint.calls[1].args[seed.venue].kind == "utterance"
    assert [effect.change for effect in blueprint.expected_effect] == ["patched"]
    style = StyleKnobs(
        desc_lang="vi",
        naming="snake",
        optional_density=0,
        enum_vs_free=0,
        id_prefix_style="short",
        use_xref=True,
        use_one_of=False,
    )
    effects = {tool.name: tool.effect.kind for tool in seed.schema(style).tools}
    assert effects[seed.draft] == "create"
    assert effects[seed.move] == "patch"
