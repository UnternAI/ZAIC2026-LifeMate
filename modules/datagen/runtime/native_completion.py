from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from typing import Mapping


from modules.datagen.contracts.core import AgentError, canonical_bytes
from modules.datagen.contracts.native_episode import (
    NativeCompletionCaptureRecord,
    NativeCompletionPacket,
    NativeEpisodeRunPlan,
)
from modules.datagen.runtime.accounting import native_accounting
from modules.datagen.runtime.episode.adapter import TokenizerLLM
from modules.datagen.runtime.native_episode import (
    NativeInputBoundFactory,
    reserve_native_request,
    resolve_episode_profile,
)
from modules.datagen.runtime.provider_verify import decode_native_response
from modules.datagen.runtime.providers.base import ProviderError
from modules.datagen.runtime.storage.ledger import BudgetExceeded, Ledger
from modules.datagen.runtime.storage.episode_store.db import BudgetExhausted
from modules.datagen.runtime.transport import send_prepared


@dataclass(frozen=True)
class NativeStudentGeneration:
    text: str
    request_hash: str
    served_model: str | None
    termination: str
    capture_ids: tuple[str, ...]
    forced_close: bool
