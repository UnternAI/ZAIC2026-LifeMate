import hashlib

from dataclasses import dataclass

from modules.datagen.contracts.episodes.gen import BlueprintGen
from modules.datagen.contracts.episodes.gen import EffectClaimGen
from modules.datagen.contracts.episodes.gen import EmptyReasonGen
from modules.datagen.contracts.episodes.gen import PlannedCallGen
from modules.datagen.contracts.episodes.gen import ValueRefGen
from modules.datagen.contracts.episodes.gen import WorldGen
from modules.datagen.world.appspec import AppSpec
from modules.datagen.world.appspec import Collection
from modules.datagen.world.appspec import FieldSpec
from modules.datagen.world.appspec import Param
from modules.datagen.world.appspec import StyleKnobs
from modules.datagen.world.appspec import ToolSpec

from modules.datagen.sources.curriculum.policy import PHENOMENA
from modules.datagen.sources.curriculum.policy import spoken_workflow_value


def normalize_workflow_blueprint(blueprint: BlueprintGen) -> BlueprintGen:

    literals = {
        ref.literal: spoken_workflow_value(ref.literal)
        for call in blueprint.calls
        for ref in call.args.values()
        if ref.kind == "utterance" and isinstance(ref.literal, str)
    }
    calls = tuple(
        call.model_copy(
            update={
                "args": {
                    name: ref.model_copy(update={"literal": literals[ref.literal]})
                    if ref.kind == "utterance" and isinstance(ref.literal, str)
                    else ref
                    for name, ref in call.args.items()
                },
            }
        )
        for call in blueprint.calls
    )
    effects = tuple(
        effect.model_copy(
            update={
                "fields": {
                    name: literals.get(value, value)
                    if isinstance(value, str)
                    else value
                    for name, value in effect.fields.items()
                },
            }
        )
        for effect in blueprint.expected_effect
    )
    return blueprint.model_copy(
        update={
            "calls": calls,
            "expected_effect": effects,
            "must_say": tuple(
                spoken_workflow_value(value) for value in blueprint.must_say
            ),
        }
    )


@dataclass(frozen=True)
class WorkflowSeed:
    app: str
    subject: str
    collection: str
    title: str
    venue: str
    record_id: str
    draft: str
    confirm: str
    search: str
    existing_name: str
    existing_venue: str
    new_name: str
    new_venue: str
