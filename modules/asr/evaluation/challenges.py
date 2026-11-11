from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from typing import Any, Literal
from urllib.parse import urlsplit


from pydantic import BaseModel, ConfigDict, Field


from .cohort import guarded_path, sha256_file
from .confusions import CATEGORIES
from .model_identity import assert_live_model_binding, validate_live_model_identity


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class LocalQwenClient(ChatClient):
    provider = 'local_qwen_open_source'
    alias_tool_names = False


    def _check_model(self, model):
        if model != 'base':
            raise ValueError('Challenge author and verifier must use the local base model')


class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class Profile(Contract):
    name: str = ''
    city: str = ''
    home_address: str = ''
    work_address: str = ''


class Context(Contract):
    user_profile: Profile
    installed_apps: dict[str, str]


class ToolCall(Contract):
    name: str
    arguments: dict[str, Any]


class HistoryTurn(Contract):
    role: Literal['assistant', 'user']
    text: str
    tool_results: list[dict[str, Any]]
    tool_calls: list[ToolCall]


class AuthoredChallenge(Contract):
    domain_id: str = Field(min_length=3, max_length=64, pattern=r'^[a-z][a-z0-9_-]*$')
    app_name: str = Field(min_length=2, max_length=96)
    app_schema: str = Field(min_length=10, max_length=2000)
    context: Context
    history: list[HistoryTurn] = Field(max_length=6)
    utterance: str = Field(min_length=5, max_length=500)
    mentioned_entities: list[str] = Field(min_length=1, max_length=3)
    distractor_entities: list[str] = Field(min_length=1, max_length=3)


class EntityEvidence(Contract):
    entity: str
    utterance_span: str
    source: Literal['profile', 'structured', 'assistant', 'context_absent']


class BlindVerification(Contract):
    status: Literal['unambiguous', 'ambiguous', 'invalid']
    mentioned_entities: list[str] = Field(max_length=6)
    distractor_entities: list[str] = Field(max_length=6)
    evidence: list[EntityEvidence] = Field(max_length=6)
    reason: str = Field(min_length=1, max_length=600)


def planned_groups(counts, count):
    supported = [group for group in CATEGORIES if counts[group] > 0]
    if type(count) is not int or not 1 <= count <= 100 or not supported:
        raise ValueError('Need 1..100 cases and supported abstract categories')
    return [supported[index % len(supported)] for index in range(count)]


def selector_input(case):

    return dict(context=case.context.model_dump(), history=[h.model_dump() for h in case.history])


def verifier_input(case):
    return dict(app_name=case.app_name, app_schema=case.app_schema,
                **selector_input(case), utterance=case.utterance)


def request(schema, messages, *, model='base', max_tokens=1536):
    if model != 'base':
        raise ValueError('Only base is permitted')
    return dict(model=model, messages=messages, temperature=0, seed=SEED, max_tokens=max_tokens,
                chat_template_kwargs={'enable_thinking': False},
                response_format={'type': 'json_schema', 'json_schema': {
                    'name': schema.__name__, 'schema': schema.model_json_schema(), 'strict': True}})


PROMPT_PROFILES = ('original_v1', 'compact_v2')


def prompt_profile_spec(profile):
    if profile not in PROMPT_PROFILES:
        raise ValueError('Unknown author prompt profile')
    return dict(system=ORIGINAL_AUTHOR_SYSTEM if profile == 'original_v1' else COMPACT_AUTHOR_SYSTEM,
                guidance=GROUP_GUIDANCE if profile == 'original_v1' else COMPACT_GROUP_GUIDANCE,
                novelty='Choose a different invented domain/name family for this slot.')


def key(text):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFC', text).casefold()))


def contains(text, entity):
    return bool(key(entity)) and (' ' + key(entity) + ' ') in (' ' + key(text) + ' ')


def string_values(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from string_values(child)
    elif isinstance(value, list):
        for child in value:
            yield from string_values(child)


def sources(case, entity):
    visible = selector_input(case)
    found = set()
    if any(contains(text, entity) for text in string_values(visible['context']['user_profile'])):
        found.add('profile')
    for turn in visible['history']:
        if turn['role'] == 'assistant':
            if any(contains(text, entity) for text in string_values([turn['tool_results'], turn['tool_calls']])):
                found.add('structured')
            if contains(turn['text'], entity):
                found.add('assistant')
    return found


def check_verification(case, verification):
    if verification.status != 'unambiguous':
        raise ValueError('Blind verifier did not establish unambiguous input')
    for field in ('mentioned_entities', 'distractor_entities'):
        expected, actual = getattr(case, field), getattr(verification, field)
        if len({key(e) for e in actual}) != len(actual) or {key(e) for e in expected} != {key(e) for e in actual}:
            raise ValueError('Blind entity counts/identities disagree')
    evidence = verification.evidence
    if len(evidence) != len(case.mentioned_entities) or {key(e.entity) for e in evidence} != {
            key(e) for e in case.mentioned_entities}:
        raise ValueError('Missing or duplicate blind grounding evidence')
    for row in evidence:
        actual_sources = sources(case, row.entity)
        if (key(row.entity) != key(row.utterance_span) or not contains(case.utterance, row.utterance_span)
                or (row.source == 'context_absent' and actual_sources)
                or (row.source != 'context_absent' and row.source not in actual_sources)):
            raise ValueError('Blind grounding evidence is invalid')


def candidate_coverage(case, *, ner=None):
    from modules.asr.hotwords import build_hotwords
    from modules.asr.contextual import select_hotwords
    selections = dict(legacy=build_hotwords(selector_input(case)),
                      m1=select_hotwords(selector_input(case)).words)
    if ner is not None:
        selections['ner'] = select_hotwords(selector_input(case), ner=ner).words
    report = {}
    for variant, words in selections.items():
        selected = {key(word) for word in words}
        report[variant] = dict(selected=len(words), mentioned=len(case.mentioned_entities),
            mentioned_selected=sum(key(e) in selected for e in case.mentioned_entities),
            distractors=len(case.distractor_entities),
            distractors_selected=sum(key(e) in selected for e in case.distractor_entities))
    if ner is None:
        report['ner'] = dict(status='blocked', reason='Real NER callable not injected')
    return report


def parse_result(result, schema, model='base'):
    if result.finish_reason != 'stop':
        raise ValueError('Truncated/nonterminal model response')
    if result.model_returned != model or result.tool_calls:
        raise ValueError('Unexpected returned model identity or tool calls')
    return schema.model_validate_json(result.content)


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
