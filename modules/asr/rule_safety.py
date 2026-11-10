from __future__ import annotations

import re
import unicodedata


def safe_text(text: str) -> str:

    if not isinstance(text, str):
        raise ValueError('ASR text must be a string')
    return text


_NUMBERS = {_number_words(n): n for n in range(60)}
_NUMBERS.update({str(n): n for n in range(60)})


_TOKEN = re.compile(r'[^\W_]+', re.UNICODE)
