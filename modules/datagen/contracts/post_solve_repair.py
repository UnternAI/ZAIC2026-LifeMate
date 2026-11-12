from typing import Literal

from pydantic import JsonValue

from modules.datagen.contracts.native import Contract, Digest, Nonempty


class PostSolveReceipt(Contract):
    schema_version: Literal["post_solve_repair.v1"] = "post_solve_repair.v1"
    scope: Nonempty
    phase: Literal["started", "completed"]
    input_hash: Digest
    payload: dict[str, JsonValue]
