from typing import Annotated, Literal

from pydantic import Field, JsonValue, model_validator

from modules.datagen.contracts.native import Contract, Digest, Nonempty, canonical_hash


class PackRepairGrant(Contract):


    file: Nonempty
    pointer: Nonempty


class PackRepairReplacement(Contract):


    op: Literal["replace"] = "replace"
    file: Nonempty
    pointer: Nonempty
    value: JsonValue


class PackRepairPatch(Contract):


    input_hash: Digest
    replacements: Annotated[tuple[PackRepairReplacement, ...], Field(min_length=1, max_length=128)]


class PackRepairFile(Contract):
    file: Nonempty
    sha256: Digest
    size_bytes: Annotated[int, Field(ge=0)]


class PackRepairJob(Contract):


    schema_version: Literal["authored_pack_repair_job.v1"] = "authored_pack_repair_job.v1"
    source_root: Nonempty
    ticket_path: Nonempty
    family_id: Nonempty
    route: Literal["repair_case"] = "repair_case"
    files: Annotated[tuple[PackRepairFile, ...], Field(min_length=1)]
    ticket_sha256: Digest
    grants: Annotated[tuple[PackRepairGrant, ...], Field(min_length=1, max_length=128)]
    invariants_hash: Digest
    input_hash: Digest

    @model_validator(mode="after")
    def check_hash(self):
        if self.input_hash != canonical_hash(self.model_dump(mode="json", exclude={"input_hash"})):
            raise ValueError("repair job input hash does not match frozen fields")
        return self


class PackRepairReceipt(Contract):


    schema_version: Literal["authored_pack_repair.v1"] = "authored_pack_repair.v1"
    scope: Nonempty
    phase: Literal["started", "completed"]
    input_hash: Digest
    payload: dict[str, JsonValue]
