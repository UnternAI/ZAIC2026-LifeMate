from __future__ import annotations
import copy
from evidence_index import build_index, canonical

VISIBLE = {'request', 'context', 'history', 'catalog', 'observations'}
CONTEXT = {'current_time', 'timezone', 'location', 'user_profile', 'installed_apps'}
HISTORY = {'role', 'audio_text', 'text', 'tool_calls', 'tool_results'}


def teacher_packet(row):
    visible = row['visible_input']
    if not isinstance(visible, dict) or set(visible) != VISIBLE:
        raise ValueError('Unexpected visible fields')
    if not isinstance(visible['request'], str) or not isinstance(visible['context'], dict):
        raise ValueError('Invalid request/context')
    if set(visible['context']) - CONTEXT:
        raise ValueError('Unknown context field')
    if not isinstance(visible['history'], list) or not isinstance(visible['observations'], list):
        raise ValueError('Invalid prefix lists')
    for turn in visible['history']:
        if not isinstance(turn, dict) or set(turn) - HISTORY:
            raise ValueError('Unknown history field')
    for observation in visible['observations']:
        if not isinstance(observation, dict) or set(observation) != {'call', 'result'}:
            raise ValueError('Unknown observation field')
        call = observation['call']
        if not isinstance(call, dict) or set(call) != {'name', 'arguments'}:
            raise ValueError('Invalid prior call')
    catalog = visible['catalog']
    if not isinstance(catalog, dict) or set(catalog) != {'apps'} or not isinstance(catalog['apps'], list):
        raise ValueError('Unknown catalog envelope')
    for app in catalog['apps']:
        if not isinstance(app, dict) or set(app) - {'id', 'name_vi', 'group', 'description', 'tools'}:
            raise ValueError('Unknown app envelope')
        for tool in app['tools']:
            if not isinstance(tool, dict) or set(tool) - {'name', 'app', 'kind', 'description', 'parameters', 'returns'}:
                raise ValueError('Unknown tool envelope')


    canonical(visible)
    visible = copy.deepcopy(visible)
    return {'visible_input': visible, 'evidence_index': build_index(visible)}


def review_packet(row, candidate):
    return {**teacher_packet(row), 'candidate': copy.deepcopy(candidate)}


def _object(props):
    return {'type': 'object', 'properties': props, 'required': list(props), 'additionalProperties': False}


def candidate_schema(packet):


    decisions = [_object({'kind': {'type': 'string', 'enum': ['stop']},
                          'name': {'type': 'null'}, 'arguments': _object({})})]
    for app in packet['visible_input']['catalog']['apps']:
        for tool in app['tools']:
            args = copy.deepcopy(tool['parameters'])
            args['type'] = 'object'
            args['additionalProperties'] = False
            args.setdefault('properties', {})
            args.setdefault('required', [])

            def clean(value):
                if isinstance(value, dict):
                    return {k: clean(v) for k, v in value.items() if not k.startswith('x-')}
                if isinstance(value, list): return [clean(v) for v in value]
                return value
            decisions.append(_object({'kind': {'type': 'string', 'enum': ['call']},
                'name': {'type': 'string', 'enum': [tool['name']]}, 'arguments': clean(args)}))
    return _object({'rationale': {'type': 'string'}, 'decision': {'anyOf': decisions},
                    'evidence_ids': {'type': 'array', 'items': {'type': 'string'}},
                    'evidence_status': {'type': 'string', 'enum': ['sufficient', 'insufficient']}})


REVIEW_SCHEMA = _object({'verdict': {'type': 'string', 'enum': ['pass', 'flag']},
    'claims': {'type': 'array', 'items': _object({
        'claim': {'type': 'string'}, 'evidence_ids': {'type': 'array', 'items': {'type': 'string'}},
        'assessment': {'type': 'string', 'enum': ['supported', 'contradicted', 'insufficient']},
        'issue_type': {'type': 'string', 'enum': ['entity', 'time', 'schema', 'negation', 'completion', 'status', 'other', 'style']},
        'severity': {'type': 'string', 'enum': ['none', 'minor', 'major']}, 'notes': {'type': 'string'}})}})
