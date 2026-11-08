from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAX_REQUESTS = 89
HALTED = {'halted_protocol', 'halted_uncertain'}


def load(path):
    return strict_json(guarded_path(path).read_bytes())

@contextmanager
def run_lock(out):
    path = Path(out)/'run.lock'
    if path.is_symlink():
        raise ValueError('Symlink lock refused')
    with path.open('a+b') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Run already locked') from None
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def metrics(value, receipt):
    choices = value.get('choices')
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    message = choice.get('message') or {}
    if not isinstance(message, dict):
        message = {}
    fields = {k: message[k] for k in ('reasoning', 'reasoning_content') if k in message}
    texts = [v for v in fields.values() if isinstance(v, str) and v.strip()]
    availability = ('malformed' if any(not isinstance(v, str) for v in fields.values()) else
                    'conflicting' if len(set(texts)) > 1 else 'available' if texts else 'absent')
    return {'usage': value.get('usage'), 'elapsed_seconds': receipt.get('elapsed_seconds'),
        'reasoning_fields': fields, 'reasoning_availability': availability,
        'provider_request_ids': receipt.get('provider_request_ids', {}), 'provider_response_id': value.get('id'),
        'finish_reason': choice.get('finish_reason'), 'model': value.get('model')}

def audit_response(packet, response_raw, receipt, token_count):

    row = {'packet': packet}
    errors, candidate, count, validation, provider_metrics = [], None, None, {}, {}
    try:
        value = strict_json(response_raw)
        if not isinstance(value, dict):
            raise ValueError('Response must be object')
        provider_metrics = metrics(value, receipt)
        choices = value.get('choices')
        if value.get('model') != MODEL:
            errors.append('model_mismatch')
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError('Expected exactly one choice')
        choice = choices[0]
        if choice.get('finish_reason') != 'stop':
            errors.append('abnormal_finish')
        message = choice.get('message')
        if not isinstance(message, dict):
            raise ValueError('Missing message')
        if message.get('tool_calls') or message.get('function_call'):
            errors.append('actual_tool_calls')
        candidate = strict_json(message['content'])
        validation = contract.validate_candidate(row['packet'], candidate, token_count)
        if isinstance(candidate, dict) and isinstance(candidate.get('rationale'), str):
            count = token_count(candidate['rationale'])
        if not validation.get('passed', False):
            errors.extend(validation.get('reasons', validation.get('errors', ['invalid_candidate'])))
        if count is not None and count > 192:
            errors.append('rationale_too_long')
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        errors.append('parse_or_schema:' + type(exc).__name__)
    return {'status': 'failed' if errors else 'confirmed', 'candidate': candidate,
        'protocol_errors': sorted(set(errors)), 'validation': validation, 'rationale_tokens': count,
        'metrics': provider_metrics}


def verify_bound_response(out, key):

    return verify_confirmed(out, key, require_protocol_clean=False)
