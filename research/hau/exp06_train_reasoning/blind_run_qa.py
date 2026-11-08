from __future__ import annotations
import argparse
import concurrent.futures
import copy
import fcntl
import json
from pathlib import Path

from prepare import digest, file_hash, load, save, safe_run
from blind_benchmark import FIXTURES, fixture_hash, load_bank, reviewer_tasks, summarize, validate_oracle_approval, dry_run
from blind_generate import (BlindModal, Budget, audit_result, candidate_tokenizer, initialize,
                            prompt_text, row_key, run_rows, verify, wire_call)
from blind_generate import expected_client
from blind_verify import validate_review
from export import audit_response


def fixed_key(task):

    return 'fixed_' + digest(task['payload'])[:24]


def report(out, independent_audit=None):
    manifest, rows = verify(out)
    bank = load(out/'fixtures.json')
    if file_hash(out/'fixtures.json') != manifest['metadata']['fixture_snapshot_sha256']:
        raise ValueError('Fixture snapshot changed')
    if manifest['metadata']['fixture_sha256'] != fixture_hash():
        raise ValueError('Current fixture changed; audit with frozen source')
    if file_hash(out/'oracle_review.json') != manifest['metadata']['oracle_snapshot_sha256']:
        raise ValueError('Oracle approval changed')
    validate_oracle_approval(load(out/'oracle_review.json'), bank)
    preflight = audit_result(out, rows[0])
    generated = {}; reviewed = {}; review_records = []; protocol_errors = 0; boundary_errors = 0
    for case, row in zip(bank['cases'], rows[1:]):
        result = audit_result(out, row)
        if result.get('candidate') is not None: generated[case['case_id']] = result['candidate']
        validation = result.get('validation') or {}
        if not validation.get('shape_passed') or result.get('error_type') or not (result.get('review') or {}).get('valid'):
            protocol_errors += 1
        if not validation.get('passed'): boundary_errors += 1
        review_records.append({'case_id': case['case_id'], 'visible_input': row['visible_input'],
                               'candidate': result.get('candidate'), 'result': result, 'oracle': case['oracle']})
    for task in reviewer_tasks(bank):
        result = audit_fixed(out, task)
        if (result.get('review') or {}).get('valid'):
            reviewed[(task['case_id'], task['variant'])] = result['review']['verdict']
        else: protocol_errors += 1
    first_pass = bool((preflight.get('validation') or {}).get('passed') and not preflight.get('error_type'))
    budget = load(out/'budget.json') if (out/'budget.json').exists() else {'reserved': []}
    summary = summarize(bank, generated, reviewed, independent_audit, boundary_errors=boundary_errors,
                        protocol_errors=protocol_errors, requests_reserved=len(budget['reserved']), preflight_pass=first_pass)
    save(out/'qa_review_records.json', review_records)
    save(out/'qa_summary.json', summary)
    return summary


def verify_live_gate(out):
    out = safe_run(out)
    manifest, _ = verify(out, check_sources=True)
    audit_path = out/'independent_semantic_review.json'
    if manifest['lane'] != 'qa' or not audit_path.exists():
        raise ValueError('Independent QA semantic review required')
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = report(out, load(audit_path))
    if not summary['gate_pass']:
        raise ValueError('Blind QA gate failed; train pilot is prohibited')
    return {'qa_manifest_sha256': file_hash(out/'manifest.json'),
            'qa_summary_sha256': file_hash(out/'qa_summary.json'),
            'independent_semantic_sha256': file_hash(audit_path)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--oracle-review', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.out, execute=args.execute, oracle_review=args.oracle_review), ensure_ascii=False, indent=2))
