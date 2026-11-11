from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING; from typing import Sequence

from pydantic import ValidationError

from modules.datagen.contracts.native import GateResult
from modules.datagen.checks.episode import make_result
from modules.datagen.runtime.episode.adapter import tool_map_from_catalog; from modules.datagen.runtime.episode.adapter import harness_modules
from modules.datagen.runtime.episode.backends import send
from modules.datagen.runtime.episode.blind import critic_messages
from modules.datagen.runtime.providers.base import ChatRequest
from modules.datagen.runtime.providers.codec import ToolNameCodec
from modules.datagen.contracts.episodes.gen import CriticVerdictGen
from modules.datagen.contracts.episodes.work import PublicSession; from modules.datagen.contracts.episodes.work import Track; from modules.datagen.contracts.episodes.work import Turn

if TYPE_CHECKING:
    from modules.datagen.agents.native.solver import SolveCtx

GATE = "CRITIC"


@dataclass(frozen=True)
class CriticReport:
    verdict: CriticVerdictGen | None
    result: GateResult
    request_sha256: str


def parse_verdict(content: str | None, codec: ToolNameCodec) -> CriticVerdictGen | None:

    try:
        v = CriticVerdictGen.model_validate(json.loads(content or ""))
    except (ValueError, ValidationError):
        return None
    return v.model_copy(update={"tool": codec.to_real(v.tool)}) if v.tool else v
