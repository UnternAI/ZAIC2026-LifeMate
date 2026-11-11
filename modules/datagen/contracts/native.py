from __future__ import annotations

import dataclasses
import hashlib
import json
from decimal import Decimal
from pathlib import Path
from typing import Annotated
from typing import Literal

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import JsonValue
from pydantic import model_validator

Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Nonempty = Annotated[str, Field(min_length=1)]
Disposition = Literal["accepted", "rejected", "blocked_infra", "unsent"]
RejectKind = Literal[
    "fail", "unknown"
]


class Contract(BaseModel):


    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


def _default(obj: object) -> object:

    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
    if isinstance(obj, (set, frozenset)):
        return sorted(
            obj, key=lambda x: json.dumps(x, sort_keys=True, default=_default)
        )
    if isinstance(obj, (Decimal, Path)):
        return str(obj)
    raise TypeError(f"not canonically serialisable: {type(obj).__name__}")


def canonical_bytes(value: object) -> bytes:

    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
        default=_default,
    ).encode("utf-8")


def canonical_hash(value: object) -> str:

    data = (
        bytes(value)
        if isinstance(value, (bytes, bytearray))
        else canonical_bytes(value)
    )
    return hashlib.sha256(data).hexdigest()


class ArtifactRef(Contract):
    sha256: Digest
    uri: Nonempty
    size_bytes: Annotated[int, Field(ge=0)]


class ToolCall(Contract):
    name: Nonempty = Field(description="Exact tool name from the visible catalog")
    arguments: dict[str, JsonValue] = Field(
        description="Arguments supported by visible evidence"
    )


class GateResult(Contract):
    name: Nonempty
    status: Literal["pass", "fail", "unknown"]
    reason_codes: Annotated[tuple[Nonempty, ...], Field(min_length=1)]
    input_hash: Digest
    checker_hash: Digest
    criteria_hash: Digest
    evidence_refs: tuple[ArtifactRef, ...]
    applicability_ref: ArtifactRef | None = None

    @model_validator(mode="after")
    def pass_needs_evidence(self) -> GateResult:
        if self.status == "pass" and not self.evidence_refs:
            raise ValueError("a passing gate requires captured evidence")
        return self
