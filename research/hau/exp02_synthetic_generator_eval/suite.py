import copy
import hashlib
import json
import random
from datetime import datetime, timedelta

ASK = 'sys.ask_missing_info'


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(raw.encode()).hexdigest()


def object_schema(properties, required):
    return {'type': 'object', 'properties': properties, 'required': required,
            'additionalProperties': False}


class ToyEnv:

    def __init__(self, case):
        self.case = case
        self.state = {'sessions': []}
        self.calls = []
        self.schema_errors = 0

    def call(self, call):
        self.calls.append(copy.deepcopy(call))
        tools = {t['name']: t for t in self.case['catalog']}
        name, args = call.get('name'), call.get('arguments')
        try:
            if set(call) != {'name', 'arguments'} or name not in tools:
                raise ValueError('unknown_tool_or_call_shape')
            validate(args, tools[name]['parameters'])
        except (ValueError, TypeError):
            self.schema_errors += 1
            return {'ok': False, 'error': 'schema_rejected'}
        m = self.case['mapping']
        if name == m['read']:
            return {'ok': True, 'items': copy.deepcopy(self.case['initial_items'])}
        if name == ASK:
            return {'ok': True, 'asked': args['params']}
        if args[m['ref']] not in {e['key'] for e in self.case['initial_items']}:
            return {'ok': True, 'done': False, 'reason': 'unknown_reference'}
        session = dict(args)
        session.setdefault(m['option'], 'routine')
        self.state['sessions'].append(session)
        return {'ok': True, 'done': True}
