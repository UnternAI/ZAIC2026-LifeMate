from __future__ import annotations
from pathlib import PurePosixPath
from pathlib import PureWindowsPath
from typing import Annotated
from typing import Literal
from pydantic import Field
from pydantic import computed_field
from pydantic import field_validator
from pydantic import model_validator
from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import CaseVersion
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import Digest
from modules.datagen.contracts.core import Nonempty
from modules.datagen.runtime.environments.train import validate_train_source_id


class InputRef(Contract):
    root_id: Nonempty
    path: Nonempty
    sha256: Digest
    size_bytes: Annotated[int, Field(strict=True, ge=0)]
    _relative = field_validator("path")(relative_path)


class TwinPair(Contract):
    pair_id: Nonempty
    act_slot: Nonempty
    ask_slot: Nonempty
    act_draft: InputRef
    ask_draft: InputRef
    permitted_world_paths: tuple[Nonempty, ...]


class TokenizerInputs(Contract):
    root_id: Nonempty
    directory: Nonempty
    files: tuple[InputRef, ...]
    runtime: tuple[tuple[Nonempty, Nonempty], ...]
    template_hash: Digest
    _relative = field_validator("directory")(relative_path)


class LineageInputs(Contract):
    schema_version: Literal["1"]
    edges: tuple[tuple[Nonempty, Nonempty], ...]


class OperatorInputs(Contract):
    schema_version: Literal["1"]
    roots: dict[Nonempty, Nonempty]
    train: InputRef | None = None
    cache: InputRef | None = None
    catalog: InputRef | None = None
    split: InputRef | None = None
    lineage: InputRef | None = None
    criteria: InputRef | None = None
    selection: InputRef | None = None
    roles: InputRef | None = None
    tokenizer: TokenizerInputs | None = None
    runtime: RuntimeInputs | None = None
    train_slots: tuple[TrainSlot, ...]
    twins: tuple[TwinPair, ...]
    evidence: dict[str, InputRef]
    license_identities: dict[Nonempty, Nonempty]


class AdmissionIssue(Contract):
    prerequisite: Nonempty
    reason: Nonempty
    stage: Literal["inspect", "prepare", "execute"]
    status: Literal["ready", "missing", "invalid", "unknown"]
    reference: str | None = None


class AdmissionReport(Contract):
    recipe_hash: Digest
    inputs_hash: Digest
    suite_hash: Digest
    issues: tuple[AdmissionIssue, ...]

    @computed_field
    @property
    def assembly_ready(self) -> bool:
        return all(
            i.status == "ready"
            for i in self.issues
            if i.stage in ("inspect", "prepare")
        )

    @computed_field
    @property
    def execute_ready(self) -> bool:
        return all(i.status == "ready" for i in self.issues)


class PreparedPayload(Contract):
    schema_version: Literal["1"]
    inputs_manifest: ArtifactRef
    cases: tuple[CaseVersion, ...]
    pairs: tuple[TwinPair, ...]
    source_manifest: ArtifactRef
    split_manifest: ArtifactRef
    criteria_registry: ArtifactRef
    selection_policy: ArtifactRef
    role_registry: ArtifactRef
    artifact_refs: tuple[ArtifactRef, ...]

    @model_validator(mode="after")
    def raw_drafts(self):
        if any(
            c.twin is not None
            or c.history_projection_refs
            or c.catalog_order_ref is not None
            for c in self.cases
        ):
            raise ValueError(
                "seal contains raw drafts, never frozen twins or history refs"
            )
        if len({c.slot_id for c in self.cases}) != len(self.cases):
            raise ValueError("duplicate sealed slot")
        return self
