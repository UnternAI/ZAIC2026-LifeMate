from __future__ import annotations

import re
import unicodedata


def apply(text: str, steps=("lam", "kem", "email")) -> str:
    for s in steps:
        text = STEPS[s](text)
    return text
