from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass(frozen=True)
class Hint:
    kind: str
    span: str
    value: str

    def render(self) -> str:
        return f'"{self.span}" -> {self.value}'


def _tok(text: str) -> list[str]:
    t = unicodedata.normalize("NFC", text.lower())
    t = re.sub(r"(\d)\s*k\b", r"\1 k", t)
    return re.findall(r"\d+(?:[.,]\d+)?|[^\W\d_]+", t)


ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2})?")
