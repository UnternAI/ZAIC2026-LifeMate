from enum import StrEnum
from pathlib import Path
from copy import deepcopy
import json
import re
from typing import Literal

from pydantic import Field, JsonValue, model_validator
import yaml

from .core import Contract
from .recipes import UniqueSafeLoader


class Pipeline(StrEnum):
    ENRICH = "enrich"
    SYNTHESIZE = "synthesize"
    SUPPLIED = "supplied"
    DIAGNOSE = "diagnose"
    RELEASE = "release"


class PromptSwitchParameters(Contract):


    packet: str = Field(min_length=1)
    arm: Literal[
        "router", "oracle", "cond", "core_e3", "v75pkg", "v75pkg_oracle", "v75pkg_tf", "v75pkg_en", "v75pkg_en_oracle",
        "v75pkg_en2", "v75pkg_en2_r3", "v75pkg_en2_oracle",
    ] | None = None
    max_blocks: int | None = Field(default=None, ge=0, strict=True)
    select: Literal["conditional"] | None = None
    exclude: list[str] = []
    limit: int | None = Field(default=None, ge=1, strict=True)
    per_sample: int | None = Field(default=None, ge=1, strict=True)
    seed: int | None = Field(default=None, strict=True)


class TaskRecipe(Contract):
    version: Literal["4"] = "4"
    recipe_type: Literal["preparation_task"] = "preparation_task"
    pipeline: Pipeline
    name: str = Field(min_length=1)
    task: PreparationTask
    parameters: dict[str, JsonValue] = {}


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
