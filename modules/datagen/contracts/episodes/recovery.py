from typing import Literal

from pydantic import Field, StrictInt, model_validator

from modules.datagen.contracts.native import Contract, Digest, Nonempty

COUNTER_RECOVERY_TAG = "business_recovery:counter_bounds.v1"


class CounterRecovery(Contract):
    version: Literal["counter_bounds.v1"]
    failed_call_index: Literal[1]
    retry_call_index: Literal[2]
    tool: Nonempty
    spec_sha256: Digest
    effect_sha256: Digest
    world_sha256: Digest
    target_id: Nonempty
    target_label_field: Nonempty
    initial_delta: StrictInt = Field(gt=0)
    retry_delta: StrictInt = Field(gt=0)
    authorization_clause: Nonempty

    @model_validator(mode="after")
    def _smaller_retry(self):
        if self.retry_delta >= self.initial_delta:
            raise ValueError("recovery requires a smaller, different positive delta")
        return self
