from __future__ import annotations
from decimal import Decimal
from pathlib import Path
import re
from typing import Annotated
from typing import Literal
import yaml
from pydantic import Field
from pydantic import model_validator
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import Digest
from modules.datagen.contracts.core import Nonempty
from modules.datagen.contracts.core import canonical_hash


class UniqueSafeLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in result:
                raise ValueError("duplicate or non-string YAML key")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


class CeilingConfig(Contract):
    requests: Annotated[int, Field(strict=True, gt=0)] | None = None
    tokens: Annotated[int, Field(strict=True, gt=0)] | None = None
    usd: Annotated[Decimal, Field(gt=0)] | None = None


from modules.datagen.runtime.profiles import RuntimeFactoryID
from modules.datagen.runtime.profiles import RoleModelRegistry


class RecipeConfig(Contract):
    pipeline: Literal["synthesize"] = "synthesize"
    recipe_type: Literal["verified_episode"] = "verified_episode"
    version: Literal["1"] = "1"
    name: Nonempty
    runtime_factory: RuntimeFactoryID = RuntimeFactoryID.PROFILED
    role_registry: RoleModelRegistry | None = None
    teacher: TeacherConfig
    asr_slots: Annotated[int, Field(strict=True, ge=0, le=40)] = 16
    twin_pairs: Annotated[int, Field(strict=True, ge=0, le=20)] = 12
    max_solver_attempts: Literal[40] = 40
    max_case_versions: Literal[2] = 2
    max_decisions: Literal[8] = 8
    max_audits: Literal[2] = 2
    concurrency: Literal[2] = 2
    ceilings: CeilingConfig = CeilingConfig()
    source_manifest: str | None = None
    split_manifest: str | None = None
    criteria_registry: str | None = None
    tokenizer_manifest: str | None = None
    selection_policy: str | None = None
    carry_required: bool = Field(
        default=False, strict=True, exclude_if=lambda value: not value
    )

    @model_validator(mode="after")
    def bounded_cohort(self):
        if not 1 <= self.asr_slots + 2 * self.twin_pairs <= 40:
            raise ValueError("cohort requires one to forty actual case slots")
        return self

    @property
    def digest(self):
        return canonical_hash(self)

    @property
    def slot_ids(self):
        return tuple(f"asr-{i:02}" for i in range(self.asr_slots)) + tuple(
            f"twin-{i:02}-{half}"
            for i in range(self.twin_pairs)
            for half in ("act", "ask")
        )


def load_recipe(path: str | Path) -> RecipeConfig:
    try:
        raw = yaml.load(Path(path).read_text(), Loader=UniqueSafeLoader)
        return RecipeConfig.model_validate(raw)
    except (yaml.YAMLError, TypeError, ValueError, RecursionError) as exc:
        raise ValueError("invalid strict recipe: " + str(exc)) from exc


def require_finite_ceilings(recipe):
    missing = [
        key + "_ceiling_missing"
        for key in ("requests", "tokens", "usd")
        if getattr(recipe.ceilings, key) is None
    ]
    if missing:
        raise ValueError("execution blocked: " + ", ".join(missing))
