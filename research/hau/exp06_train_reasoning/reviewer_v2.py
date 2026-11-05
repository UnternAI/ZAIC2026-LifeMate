from __future__ import annotations

import copy
from pathlib import Path

from blind_contract import teacher_packet
from blind_generate import BlindModal
from blind_verify import validate_candidate
from evidence_index import verify_index
from prepare import digest
from generate import strict_json

PROMPT_PATH = Path(__file__).with_name('reviewer_v2_prompts.md')
MIN_CLAIMS = 3
MAX_CLAIMS = 6
MAX_CLAIM_CHARS = 240
MAX_NOTE_CHARS = 500
MAX_EVIDENCE_IDS = 8


def _object(properties):
    return {'type': 'object', 'properties': properties, 'required': list(properties),
            'additionalProperties': False}


def _enum(values):
    return {'type': 'string', 'enum': list(values)}


REVIEW_V2_SCHEMA = _object({'claims': {'type': 'array', 'minItems': MIN_CLAIMS, 'maxItems': MAX_CLAIMS,
    'items': _object({
        'target': _enum(TARGETS),
        'claim': {'type': 'string', 'minLength': 1, 'maxLength': MAX_CLAIM_CHARS},
        'evidence_ids': {'type': 'array', 'minItems': 1, 'maxItems': MAX_EVIDENCE_IDS,
                         'items': {'type': 'string'}},
        'assessment': _enum(('supported', 'contradicted', 'insufficient')),
        'issue_type': _enum(ISSUE_TYPES),
        'severity': _enum(('none', 'minor', 'major')),
        'notes': {'type': 'string', 'minLength': 1, 'maxLength': MAX_NOTE_CHARS},
    })}})


def disabled_review_tools():

    return copy.deepcopy(DISABLED_REVIEW_TOOLS)


def reviewer_v2_prompt():
    return PROMPT_PATH.read_text(encoding='utf-8').strip()


class ReviewerV2(BlindModal):

    capture_sanitized_http_errors = True

    def __init__(self, max_tokens=8192, settings=None):
        if max_tokens != 8192:
            raise ValueError('Reviewer v2 recipe fixes max_tokens=8192')
        super().__init__('reviewer', max_tokens=max_tokens, settings=settings)


def validate_review_v2(review, packet, candidate):

    def invalid(reason):
        return {'valid': False, 'verdict': 'flag', 'claims': [], 'reasons': [reason]}

    try:
        entries = verify_index(packet)
    except (ValueError, TypeError, KeyError, IndexError):
        return invalid('invalid_review_packet')
    if not validate_candidate(packet, candidate)['shape_passed']:
        return invalid('invalid_review_candidate')
    if not isinstance(review, dict) or set(review) != {'claims'} or not isinstance(review['claims'], list):
        return invalid('invalid_review_v2_schema')
    claims = review['claims']
    if not MIN_CLAIMS <= len(claims) <= MAX_CLAIMS:
        return invalid('invalid_review_claim_count')
    required = set(REVIEW_V2_SCHEMA['properties']['claims']['items']['properties'])
    covered = set()
    seen = set()
    substantive = False
    for claim in claims:
        if not isinstance(claim, dict) or set(claim) != required:
            return invalid('invalid_review_claim_schema')
        if (claim['target'] not in TARGETS or claim['assessment'] not in ('supported', 'contradicted', 'insufficient')
                or claim['issue_type'] not in ISSUE_TYPES or claim['severity'] not in ('none', 'minor', 'major')):
            return invalid('invalid_review_claim_enum')
        for key, bound in (('claim', MAX_CLAIM_CHARS), ('notes', MAX_NOTE_CHARS)):
            text = claim[key]
            if not isinstance(text, str) or not text.strip() or len(text) > bound:
                return invalid('invalid_review_' + key + '_length')
        target = claim['target']
        if target == 'rationale':
            if claim['claim'] not in candidate['rationale']:
                return invalid('rationale_claim_not_original_excerpt')
        elif claim['claim'] != target:
            return invalid('review_target_field_mismatch')
        refs = claim['evidence_ids']
        if (not isinstance(refs, list) or not 1 <= len(refs) <= MAX_EVIDENCE_IDS
                or any(not isinstance(ref, str) or ref not in entries for ref in refs)
                or len(set(refs)) != len(refs)):
            return invalid('invalid_review_evidence')
        if claim['assessment'] == 'supported':
            if claim['severity'] != 'none':
                return invalid('inconsistent_supported_claim')
        else:
            if claim['severity'] == 'none':
                return invalid('missing_issue_severity')
            substantive = True
        fingerprint = (target, claim['claim'])
        if fingerprint in seen:
            return invalid('duplicate_review_claim')
        seen.add(fingerprint)
        covered.add(target)
    if covered != set(TARGETS):
        return invalid('missing_review_target_coverage')
    return {'valid': True, 'verdict': 'flag' if substantive else 'pass',
            'claims': copy.deepcopy(claims), 'reasons': []}
