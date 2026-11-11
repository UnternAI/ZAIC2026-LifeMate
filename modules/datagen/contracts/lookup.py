from typing import Literal


from modules.datagen.contracts.core import Contract


class LookupRetryTrace(Contract):
    round_index: int
    prefix_sha1: str
    outcome: Literal["accepted", "fallback", "unavailable"]
    original_request_sha256: str | None
    selected_request_sha256: str | None
