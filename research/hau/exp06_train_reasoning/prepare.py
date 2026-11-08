from __future__ import annotations
import argparse
import copy
import hashlib
import json
import random
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    allow_nan=False).encode()).hexdigest()

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Non-finite JSON')))


def behaviour(sample):
    calls = sample['label']['tool_calls']
    return 'empty' if not calls else 'ask' if any(c['name'] == 'sys.ask_missing_info' for c in calls) else 'act'

def catalog_for(sample, catalog):
    apps = []
    installed = sample['context']['installed_apps']
    for app in catalog['apps']:
        if app['id'] not in installed and app['id'] != 'sys':
            continue
        allowed = installed.get(app['id'], {}).get('tools', [])
        tools = [t for t in app['tools'] if t['name'] in allowed or
                 t['name'].split('.', 1)[-1] in allowed or t['name'] == 'sys.ask_missing_info']
        if tools:
            apps.append({**copy.deepcopy(app), 'tools': copy.deepcopy(tools)})
    return {'apps': apps}
