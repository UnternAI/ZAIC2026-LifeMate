"""Runtime text handling; candidates never replace source text."""
from __future__ import annotations

import re
import unicodedata


def enabled_from_env() -> bool:
    """Read only the shared safety switch; reject ambiguous spellings."""
    from modules.agent.v9.env import get_env

    value = get_env('V9_ASR_RULE_SAFETY', '0').strip().lower()
    if value not in {'1', 'true', 'yes', 'on', '0', 'false', 'no', 'off'}:
        raise ValueError('V9_ASR_RULE_SAFETY (V75_ASR_RULE_SAFETY) requires an explicit boolean')
    return value in {'1', 'true', 'yes', 'on'}


def safe_text(text: str) -> str:
    """Keep bytes even inside opaque IDs; normalization is only a candidate."""
    if not isinstance(text, str):
        raise ValueError('ASR text must be a string')
    return text


_DIGITS = ('không', 'một', 'hai', 'ba', 'bốn', 'năm', 'sáu', 'bảy', 'tám', 'chín')


def _number_words(n: int) -> str:
    if n < 10:
        return _DIGITS[n]
    if n < 20:
        return 'mười' + ('' if n == 10 else ' ' + ('lăm' if n == 15 else _DIGITS[n % 10]))
    tens, unit = divmod(n, 10)
    return _DIGITS[tens] + ' mươi' + ('' if unit == 0 else ' ' + ('mốt' if unit == 1 else 'lăm' if unit == 5 else _DIGITS[unit]))


_NUMBERS = {_number_words(n): n for n in range(60)}
_NUMBERS.update({str(n): n for n in range(60)})
for _n in range(21, 60, 10):
    _NUMBERS[_number_words(_n).replace('mốt', 'một')] = _n
_NUMBER_PARTS = set(' '.join(_NUMBERS).split()) | {'trăm', 'nghìn', 'ngàn', 'triệu', 'tỷ', 'tỉ', 'lẻ', 'linh', 'tư', 'nhăm'}
_TOKEN = re.compile(r'[^\W_]+', re.UNICODE)


def inspect(text: str) -> dict:
    """Return raw text and untrusted clock derivations with exact source spans.

    This is a grammar calculation, not a statement of speaker intent or date.
    No email boundary or year correction is guessed. The runtime never consumes
    this report automatically.
    """
    if not isinstance(text, str):
        raise ValueError('ASR text must be a string')
    tokens = list(_TOKEN.finditer(text))
    words = [unicodedata.normalize('NFC', t.group()).lower() for t in tokens]
    candidates = []
    for i, word in enumerate(words):
        if word != 'giờ' or i + 2 >= len(words) or words[i + 1] != 'kém':
            continue
        left = i
        while left > 0 and words[left - 1] in _NUMBER_PARTS:
            left -= 1
        right = i + 2
        while right < len(words) and words[right] in _NUMBER_PARTS:
            right += 1
        hour_words, minute_words = ' '.join(words[left:i]), ' '.join(words[i + 2:right])
        hour, minute = _NUMBERS.get(hour_words), _NUMBERS.get(minute_words)
        if hour is None or minute is None or not 2 <= hour <= 24 or not 1 <= minute <= 59:
            continue

        first, last = tokens[left].start(), tokens[right - 1].end()


        if (first and not text[first - 1].isspace()) or (last < len(text) and not text[last].isspace()):
            continue
        if any(not text[tokens[k].end():tokens[k + 1].start()].isspace() for k in range(left, right - 1)):
            continue
        candidates.append(dict(kind='clock_before', span=[first, last], source=text[first:last],
                               hour=hour - 1, minute=60 - minute, status='untrusted_derivation'))
    nfc = unicodedata.normalize('NFC', text)
    return dict(raw=text, candidates=candidates, applied=False,
                nfc_candidate=nfc if nfc != text else None)
