from __future__ import annotations

from collections import Counter
from pathlib import Path
import hashlib
import json
import re

from .contracts import contract_issues
from .manifest import digest, jsonl, scope_digest, sha256


HEX = re.compile(r'^[0-9a-f]{64}$')


def _required(session: dict) -> list[str]:
    calls = session['label']['tool_calls']
    if not isinstance(calls, list):
        raise ValueError('invalid label calls')
    kinds = ['ask' if c['name'] == 'sys.ask_missing_info' else 'call' for c in calls]
    if 'ask' in kinds[:-1]:
        raise ValueError('nonterminal ask')
    if not kinds:
        return ['no_call']
    return kinds if kinds[-1] == 'ask' else kinds + ['stop']
