from __future__ import annotations

import argparse
import concurrent.futures
import copy
import fcntl
import json
import re
import sys
import threading
from functools import lru_cache
from pathlib import Path

from prepare import HERE, ROOT, digest, file_hash, load, save, safe_run, source_pins, verify_run

sys.path.insert(0, str(HERE))
from export import audit_response
from blind_contract import teacher_packet, review_packet, candidate_schema, REVIEW_SCHEMA
from blind_verify import validate_candidate, validate_review, match_gold

MODE = 'blind_next_action_on_reference_prefix'


@lru_cache(maxsize=1)
def audit_tokenizer():
    return candidate_tokenizer()


def prompt_text(role):
    text = (HERE / 'blind_prompts.md').read_text()
    return (text.split('## Generator\n', 1)[1].split('## Reviewer\n', 1)[0]
            if role == 'generator' else text.split('## Reviewer\n', 1)[1]).strip()


class BlindModal(AnnotationModal):
    def profile(self):

        profile = super().profile()
        return {**profile, 'adapter': 'exp06-blind-prefix/v1',
                'system_sha256': digest(prompt_text(self.role))}


class Budget:
    def __init__(self, out, limit):
        self.path = out / 'budget.json'
        self.lock = threading.Lock()
        self.value = load(self.path) if self.path.exists() else {'limit': limit, 'reserved': []}
        if self.value['limit'] != limit:
            raise ValueError('Budget changed')

    def reserve(self, key):
        with self.lock:
            if key in self.value['reserved']:
                return
            if len(self.value['reserved']) >= self.value['limit']:
                raise RuntimeError('Request cap reached')
            self.value['reserved'].append(key)
            save(self.path, self.value)


def verify(out, check_sources=False):
    out = safe_run(out)
    manifest, rows = load(out/'manifest.json'), load(out/'packets.json')
    if manifest['mode'] != MODE or manifest['eligible_for_training'] is not False:
        raise ValueError('Not a blind review run')
    if digest(rows) != manifest['packets_sha256']:
        raise ValueError('Private packet changed')
    packets = [teacher_packet(row) for row in rows]
    if digest(packets) != manifest['teacher_packets_sha256'] or load(out/'teacher_packets.json') != packets:
        raise ValueError('Teacher packet changed')
    if check_sources and manifest['source_pins'] != pins():
        raise ValueError('Source changed; cannot resume generation')
    for name, expected in manifest['source_pins'].items():
        if file_hash(out/'source_snapshot'/name) != expected:
            raise ValueError('Frozen source altered')
    return manifest, rows


def result_status(result):
    if result.get('error_type'):
        return 'failed'
    validation = result.get('validation') or {}
    review = result.get('review') or {}
    if not validation.get('passed') or not review.get('valid') or review.get('verdict') != 'pass':
        return 'flagged'
    return 'provisional_match' if result.get('match', {}).get('matched') else 'unresolved_alternative'


def run_rows(out, rows, *, review=True):
    manifest, all_rows = verify(out, check_sources=True)
    allowed = {digest(r) for r in all_rows}
    if any(digest(r) not in allowed for r in rows):
        raise ValueError('Unplanned row')
    counter, token_meta = candidate_tokenizer()
    if counter is None or token_meta != manifest['tokenizer']:
        raise ValueError('Tokenizer unavailable or changed')
    clients = {r: BlindModal(r, max_tokens=8192) for r in ('generator', 'reviewer')}
    if {r: c.profile() for r, c in clients.items()} != manifest['client_profiles']:
        raise ValueError('Frozen client profile changed')
    budget = Budget(out, manifest['request_limit'])
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(process_row, out, row, clients, budget, counter, review=review) for row in rows]
        return [future.result() for future in futures]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--qa', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    print(json.dumps(pilot(args.out, args.baseline, args.qa, execute=args.execute, smoke=args.smoke), ensure_ascii=False))
