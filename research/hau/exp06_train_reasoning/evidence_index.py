from __future__ import annotations
import hashlib
import json
from validate import resolve_pointer


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def verify_index(packet):
    if packet['evidence_index'] != build_index(packet['visible_input']):
        raise ValueError('Evidence index does not match visible packet')
    for entry in packet['evidence_index']['entries']:
        resolve_pointer(packet['visible_input'], entry['pointer'])
    return {entry['id']: entry for entry in packet['evidence_index']['entries']}
