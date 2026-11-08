from __future__ import annotations

from pathlib import Path

from .data import read_wav
from .phone_fix import PHONE_RE, digit_spans, fix_phone, known_numbers, match_known
from .vi_normalize import PERIODS, Hint, _tok, annotate, render_hints


class HintBuilder:
    def __init__(self, scorer=None, split_dir: Path | None = None):

        self.scorer, self.split_dir = scorer, split_dir
