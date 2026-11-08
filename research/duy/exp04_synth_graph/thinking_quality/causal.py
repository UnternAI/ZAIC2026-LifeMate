from __future__ import annotations

import copy
import json
import re

from api_pipeline.store import digest


def reasoning_segments(text: str) -> list[dict]:
    return [{"segment_id": i, "text": s.strip()} for i, s in enumerate(
        part for part in re.split(r"(?<=[.!?])\s+|\n+", text) if part.strip())]
