from __future__ import annotations
import argparse
import copy
import hashlib
import json
import re
import subprocess
from pathlib import Path
from .contract import HERE, ROOT, canonical, digest, file_hash, load, save, teacher_packet, typed_equal, candidate_schema, candidate_tokenizer, strict_json


def safe_child(root, name):
    rel = Path(name)
    if rel.is_absolute() or '..' in rel.parts or any(p.endswith('_environment') for p in rel.parts):
        raise ValueError('Unsafe source path')
    root = root.resolve()
    original = root / rel
    if any(p.is_symlink() for p in (original, *original.parents) if p.is_relative_to(root)):
        raise ValueError('Symlink source refused')
    path = original.resolve()
    if not path.is_relative_to(root.resolve()) or any(p.endswith('_environment') for p in path.parts):
        raise ValueError('Source path escapes root')
    return path


def legacy_digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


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
