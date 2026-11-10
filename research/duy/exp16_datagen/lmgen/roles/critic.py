from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

from pydantic import ValidationError

from lmgen.contracts import GateResult
from lmgen.gates import make_result
from lmgen.harness.adapter import tool_map_from_catalog, vendored
from lmgen.harness.backends import send
from lmgen.harness.blind import critic_messages
from lmgen.providers.base import ChatRequest
from lmgen.providers.codec import ToolNameCodec
from lmgen.schemas.gen import CriticVerdictGen
from lmgen.schemas.work import PublicSession, Track, Turn

if TYPE_CHECKING:
    from lmgen.roles.solver import SolveCtx

GATE = "CRITIC"


@dataclass(frozen=True)
class CriticReport:
    verdict: CriticVerdictGen | None
    result: GateResult
    request_sha256: str


def field_guide() -> str:

    return ("Reply with one json object that follows this JSON schema:\n"
            + json.dumps(CriticVerdictGen.model_json_schema(), indent=2))


def parse_verdict(content: str | None, codec: ToolNameCodec) -> CriticVerdictGen | None:

    try:
        v = CriticVerdictGen.model_validate(json.loads(content or ""))
    except (ValueError, ValidationError):
        return None
    return v.model_copy(update={"tool": codec.to_real(v.tool)}) if v.tool else v
