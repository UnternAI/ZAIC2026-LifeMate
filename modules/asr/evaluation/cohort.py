from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

from modules.asr.contextual import select_hotwords
from modules.asr.pipeline import inference_item


def sha256_file(value):
    path = guarded_path(value)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_ids(value):
    values = guarded_path(value).read_text(encoding='utf-8-sig').split()
    if len(values) != len(set(values)):
        raise ValueError('Duplicate membership IDs')
    return validate_ids(values)


def read_train(value):
    path = guarded_path(value, train_items=True)
    rows = []
    seen = set()
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            row = json.loads(line)
            validate_ids([row['id']])
            if row['id'] in seen:
                raise ValueError('Duplicate TRAIN session ID')
            seen.add(row['id'])
            rows.append(row)
    return rows


def assert_disjoint(selected, **excluded):
    selected = validate_ids(selected)
    for name, members in excluded.items():
        if selected & set(members):
            raise ValueError(f'Frozen cohort overlaps {name}')


def metadata_strata(row):

    item = inference_item(row)
    candidates = [c for c in select_hotwords(item).candidates if c.reason == 'eligible']
    sources = {c.source for c in candidates}
    return dict(profile_entities='profile' in sources,
                structured_context_entities=bool(sources & {'tool_result', 'tool_argument', 'tool_query'}),
                assistant_context_entities=bool(sources & {'assistant_caps', 'assistant_ner'}),
                numeric_visible_context=any(any(ch.isdigit() for ch in c.text) for c in candidates),
                multi_turn=any(h['role'] == 'user' for h in item['history']),
                no_eligible_context_entities=not candidates)
