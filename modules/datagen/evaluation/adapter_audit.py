from __future__ import annotations

import hashlib
from typing import Literal

from modules.datagen.agents.prompts import rules
from modules.datagen.agents.prompts.packs.visibility import (
    PACK_MARKER,
    PromptAttachment,
    checker_public_prefix,
)
from modules.datagen.agents.prompts.router import (
    ROUTER_VERSION,
    RouteDecision,
    has_conditional,
    route,
    strip_v8_hint,
    switched_hint,
)
from modules.datagen.contracts.core import Contract, Digest, canonical_hash


class AdapterAudit(Contract):
    mode: Literal["control", "router", "cond", "core_e3"]
    router_version: str
    prompt_id: str
    blocks: tuple[str, ...]
    public_packet_hash: Digest
    instruction_hash: Digest
    attachment_hash: Digest | None = None
    component_hashes: dict[str, Digest]
    fewshot_component_hashes: dict[str, Digest]

    source_eligibility: Literal["requires_source_owner_receipt"] = (
        "requires_source_owner_receipt"
    )
