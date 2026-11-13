from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Sequence

from pydantic import ValidationError

from modules.datagen.agents.native import load_prompt
from modules.datagen.checks.episode import make_result
from modules.datagen.contracts.episodes.gen import ReviewVerdictGen
from modules.datagen.contracts.episodes.work import PublicSession
from modules.datagen.contracts.episodes.work import Track
from modules.datagen.contracts.episodes.work import Turn
from modules.datagen.contracts.native import GateResult
from modules.datagen.runtime.episode.adapter import harness_modules
from modules.datagen.runtime.episode.adapter import tool_map_from_catalog
from modules.datagen.runtime.episode.backends import send
from modules.datagen.runtime.episode.blind import reviewer_messages
from modules.datagen.runtime.providers.base import ChatRequest
from modules.datagen.runtime.providers.codec import ToolNameCodec

if TYPE_CHECKING:
    from modules.datagen.agents.native.solver import SolveCtx

GATE = "REVIEW"


@dataclass(frozen=True)
class ReviewReport:
    verdict: ReviewVerdictGen | None
    result: GateResult
    request_sha256: str


def field_guide() -> str:

    return "Reply with one JSON object that follows this JSON schema and nothing else:\n" + json.dumps(
        ReviewVerdictGen.model_json_schema(), indent=2
    )


def parse_verdict(content: str | None) -> ReviewVerdictGen | None:
    try:
        return ReviewVerdictGen.model_validate(json.loads(content or ""))
    except (ValueError, ValidationError):
        return None


def reason_codes(verdict: ReviewVerdictGen) -> list[str]:

    return [code for name, code in REASONS.items() if not getattr(verdict, name)]


def judge(verdict: ReviewVerdictGen | None) -> tuple[str, list[str]]:

    if verdict is None:
        return "unknown", ["unparsable"]
    codes = reason_codes(verdict)
    return ("fail" if codes else "pass"), codes
