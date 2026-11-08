from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
from blind_contract import teacher_packet
from evidence_index import canonical

FIXTURES = Path(__file__).parent / 'scenarios' / 'blind_fixtures.json'
QA_LIMIT = 49
GENERATOR_COUNT = 12
REVIEWER_COUNT = 24


def fixture_hash(path=FIXTURES):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_bank(path=FIXTURES):
    bank = json.loads(Path(path).read_text())
    if bank.get('eligible_for_training') is not False or len(bank['cases']) != GENERATOR_COUNT:
        raise ValueError('Expected 12 invented QA-only cases')
    seen = set()
    for case in bank['cases']:
        cid = case['case_id']
        if not cid or cid in seen:
            raise ValueError('Duplicate/empty case ID')
        seen.add(cid)
        teacher_packet(case)
        if not case['oracle']['acceptable_decisions']:
            raise ValueError('Missing private decision oracle')
        pairs = case['reviewer_candidates']
        if len(pairs) != 2 or {v['variant'] for v in pairs} != {'good', 'bad'}:
            raise ValueError('Expected one good/bad pair')
        for v in pairs:
            if v['expected_verdict'] != ('pass' if v['variant'] == 'good' else 'flag'):
                raise ValueError('Invalid pair verdict')
            materialize_candidate(case, v)
    if sum(c['control'] for c in bank['cases']) != 2:
        raise ValueError('Expected two ambiguity controls')
    return bank


def validate_oracle_approval(approval, bank, path=FIXTURES):
    if (approval.get('approved') is not True or
        approval.get('fixture_sha256') != fixture_hash(path) or
        len(approval.get('case_ids', [])) != GENERATOR_COUNT or
        set(approval.get('case_ids', [])) != {c['case_id'] for c in bank['cases']}):
        raise ValueError('Independent oracle approval missing, stale or incomplete')
    return True


def generator_payload(case):
    return teacher_packet(case)


def materialize_candidate(case, variant):
    packet = teacher_packet(case)
    entries = packet['evidence_index']['entries']
    ids = []
    for ref in variant['evidence_refs']:
        found = [e['id'] for e in entries if e['pointer'] == ref or e['pointer'].startswith(ref + '/')]
        if not found:
            raise ValueError('Fixture evidence pointer not indexed: ' + ref)
        ids.extend(found)
    candidate = copy.deepcopy(variant['candidate'])
    candidate['evidence_ids'] = list(dict.fromkeys(ids))
    return candidate


def check_generator_candidate(case, candidate):

    if not isinstance(candidate, dict):
        return {'exact_decision_match': False, 'expected_status_match': False}
    return {'exact_decision_match': any(canonical(candidate.get('decision')) == canonical(d)
                                        for d in case['oracle']['acceptable_decisions']),
            'expected_status_match': candidate.get('evidence_status') == case['oracle']['expected_evidence_status']}


def dry_run(path=FIXTURES):
    bank = load_bank(path)
    return {'mode': 'dry_run', 'generator_cases': len(bank['cases']), 'reviewer_cases': len(reviewer_tasks(bank)),
            'planned_requests': {'preflight': 1, 'generator': 12, 'semantic_review': 12, 'fixed_review': 24},
            'max_requests': QA_LIMIT, 'fixture_sha256': fixture_hash(path), 'network_requests': 0}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixtures', type=Path, default=FIXTURES)
    a = p.parse_args()
    print(json.dumps(dry_run(a.fixtures), indent=2))
