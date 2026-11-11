from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import Field, JsonValue
import yaml

from .core import Contract
from .recipes import UniqueSafeLoader


class Pipeline(StrEnum):
    ENRICH = "enrich"
    SYNTHESIZE = "synthesize"
    SUPPLIED = "supplied"
    DIAGNOSE = "diagnose"
    RELEASE = "release"


class PreparationTask(StrEnum):
    TEACHER_PACKET = "teacher_packet"
    TEMPORAL_PACKET = "temporal_packet"
    FIDELITY_PACKET = "fidelity_packet"
    ALL_STEPS_PACKET = "all_steps_packet"
    EXTRA_TEMPORAL_PACKET = "extra_temporal_packet"
    NATIVE_ASR = "native_asr"
    ASR_LINEAGE = "asr_lineage"
    SOURCE_COVERAGE = "source_coverage"
    ASK_AUDIT = "ask_audit"
    COMMIT_AUDIT = "commit_audit"
    FREETEXT_AUDIT = "freetext_audit"
    ASK_SCENARIOS = "ask_scenarios"
    SFT_BUILD = "sft_build"
    SFT_LAYER = "sft_layer"
    STUDENT_CHECK = "student_check"
    TEACHER_HISTORY = "teacher_history"
    TEACHER_PILOT_REPORT = "teacher_pilot_report"
    HINT_AB = "hint_ab"
    V8_FILL_PACKET = "v8_fill_packet"
    V8_SAMPLE_PACKET = "v8_sample_packet"
    V8_SWITCH_PACKET = "v8_switch_packet"
    TRAIN_REPAIR_PACKET = "train_repair_packet"
    GENERALIZATION_AUDIT = "generalization_audit"
    KEY_CAPACITY = "key_capacity"
    STRUCTURAL_PILOT = "structural_pilot"
    PILOT_COVERAGE = "pilot_coverage"


class TaskRecipe(Contract):
    version: Literal["4"] = "4"
    recipe_type: Literal["preparation_task"] = "preparation_task"
    pipeline: Pipeline
    name: str = Field(min_length=1)
    task: PreparationTask
    parameters: dict[str, JsonValue] = {}

    def arguments(self):
        arguments = []
        for key, value in self.parameters.items():
            if not key.replace("_", "").isalnum() or key in {
                "execute",
                "env_file",
                "runtime_factory",
                "owner_suite",
            }:
                raise ValueError("task parameters cannot install execution authority")
            if value is None or value is False:
                continue
            flag = "--" + key.replace("_", "-")
            if value is True:
                arguments.append(flag)
            elif isinstance(value, list):
                repeated = (self.task, key) in {
                    (PreparationTask.V8_FILL_PACKET, "samples"),
                    (PreparationTask.V8_SAMPLE_PACKET, "exclude"),
                    (PreparationTask.SFT_LAYER, "samples"),

                    (PreparationTask.HINT_AB, "control"),
                    (PreparationTask.HINT_AB, "samples"),
                    (PreparationTask.STRUCTURAL_PILOT, "parent"),
                }
                if not repeated:
                    arguments.append(flag)
                for item in value:
                    if isinstance(item, (dict, list)):
                        raise ValueError("task arguments must be scalar values")
                    if repeated:
                        arguments.append(flag)
                    arguments.append(str(item))
            elif isinstance(value, dict):
                raise ValueError("task arguments must be scalar values")
            else:
                arguments.extend((flag, str(value)))
        return arguments


def read_application_recipe(path):
    source = Path(path)
    if (
        source.is_symlink()
        or not source.is_file()
        or source.stat().st_size > 1024 * 1024
    ):
        raise ValueError("recipe must be an ordinary bounded file")
    raw = yaml.load(source.read_bytes(), Loader=UniqueSafeLoader)
    if not isinstance(raw, dict) or "pipeline" not in raw or "recipe_type" not in raw:
        raise ValueError(
            "recipe must declare pipeline and recipe_type; migrate it to the shared recipe format"
        )
    Pipeline(raw["pipeline"])
    return raw
