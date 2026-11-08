from __future__ import annotations
import importlib.util
from pathlib import Path
from datetime import datetime, timedelta
from blind_contract import REVIEW_SCHEMA
from evidence_index import verify_index
from validate import CONTROL, META


def _schema_error(name, arguments, catalog):

    path = Path(__file__).resolve().parents[2] / 'data/train/zaic_tools/validate.py'
    spec = importlib.util.spec_from_file_location('_exp06_train_schema', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.schema_error(name, arguments, catalog)


def typed_equal(a, b):
    if type(a) is not type(b): return False
    if isinstance(a, dict): return a.keys() == b.keys() and all(typed_equal(a[k], b[k]) for k in a)
    if isinstance(a, list): return len(a) == len(b) and all(typed_equal(x, y) for x, y in zip(a, b))
    return a == b


def decision_shape(decision):
    return (isinstance(decision, dict) and set(decision) == {'kind', 'name', 'arguments'}
            and decision.get('kind') in ('call', 'stop') and isinstance(decision.get('arguments'), dict)
            and ((decision['kind'] == 'call' and isinstance(decision['name'], str))
                 or (decision['kind'] == 'stop' and decision['name'] is None and decision['arguments'] == {})))


def validate_candidate(packet, candidate, counter=None):
    result = {'passed': False, 'shape_passed': False, 'action_passed': False, 'evidence_passed': False,
              'reasons': [], 'student_tokens': None, 'token_gate': 'unverified',
              'evidence_status': None, 'semantic_faithfulness': 'not_certified_by_deterministic_checks'}
    try: entries = verify_index(packet)
    except (ValueError, TypeError, KeyError, IndexError):
        result['reasons'] = ['invalid_evidence_index']; return result
    if (not isinstance(candidate, dict) or set(candidate) != {'rationale', 'decision', 'evidence_ids', 'evidence_status'}
            or not isinstance(candidate.get('rationale'), str)
            or candidate.get('evidence_status') not in ('sufficient', 'insufficient')
            or not isinstance(candidate.get('evidence_ids'), list)
            or any(not isinstance(x, str) for x in candidate['evidence_ids'])
            or not decision_shape(candidate.get('decision'))):
        result['reasons'] = ['invalid_candidate_schema']; return result
    result['shape_passed'] = True
    result['evidence_status'] = candidate['evidence_status']
    reasons = result['reasons']
    text = candidate['rationale'].strip()
    if not text: reasons.append('empty_rationale')
    if CONTROL.search(text): reasons.append('template_control_marker')
    if META.search(text): reasons.append('label_or_training_metacommentary')
    refs = candidate['evidence_ids']
    result['evidence_passed'] = bool(refs) and len(refs) == len(set(refs)) and all(r in entries for r in refs)
    if not result['evidence_passed']: reasons.append('invalid_or_missing_evidence_ids')
    action = candidate['decision']
    tools = {t['name']: t for app in packet['visible_input']['catalog']['apps'] for t in app['tools']}
    if action['kind'] == 'stop':
        result['action_passed'] = True
    elif action['name'] not in tools:
        reasons.append('unavailable_chosen_tool')
    else:
        tool = tools[action['name']]
        extra = set(action['arguments']) - set(tool['parameters'].get('properties', {}))
        error = _schema_error(action['name'], action['arguments'], packet['visible_input']['catalog'])
        if extra: reasons.append('extra_arguments:' + ','.join(sorted(extra)))
        if error: reasons.append('chosen_action_schema:' + error)
        result['action_passed'] = not extra and error is None
    tokens = counter(text) if counter else None
    result['student_tokens'] = tokens
    if tokens is not None:
        result['token_gate'] = 'verified_candidate_tokenizer'
        if tokens > 192: reasons.append('rationale_over_192_student_tokens')
    result['passed'] = not reasons

    return result


def match_gold(candidate, row):
    decision = candidate.get('decision') if isinstance(candidate, dict) else None
    if not decision_shape(decision): return {'agreement': 'invalid_candidate', 'matched': False}
    gold = row['gold_action']
    selected = None if decision['kind'] == 'stop' else {'name': decision['name'], 'arguments': decision['arguments']}
    matched = typed_equal(selected, gold)
    return {'agreement': 'exact' if matched else 'unresolved_alternative', 'matched': matched}


def _matches_shape(value, schema):
    typ = schema['type']
    if typ == 'object':
        return (isinstance(value, dict) and set(value) == set(schema['properties'])
                and all(_matches_shape(value[k], s) for k, s in schema['properties'].items()))
    if typ == 'array': return isinstance(value, list) and all(_matches_shape(x, schema['items']) for x in value)
    if typ == 'string': return isinstance(value, str) and ('enum' not in schema or value in schema['enum'])
    return False


def validate_review(review, packet, candidate):
    def invalid(reason): return {'valid': False, 'verdict': 'flag', 'claims': [], 'reasons': [reason]}
    if not _matches_shape(review, REVIEW_SCHEMA): return invalid('invalid_review_schema')
    try: entries = verify_index(packet)
    except (ValueError, TypeError, KeyError): return invalid('invalid_review_packet')
    if not review['claims']: return invalid('empty_review_claims')
    substantive = False
    for claim in review['claims']:
        if not claim['claim'].strip() or not claim['notes'].strip(): return invalid('empty_review_claim')
        if any(ref not in entries for ref in claim['evidence_ids']): return invalid('invalid_review_evidence')
        if not claim['evidence_ids']: return invalid('missing_review_evidence')
        if claim['assessment'] == 'supported' and claim['severity'] != 'none':
            return invalid('inconsistent_supported_claim')
        if claim['assessment'] != 'supported' and claim['issue_type'] != 'style':
            if claim['severity'] == 'none': return invalid('missing_issue_severity')
            substantive = True
    if (review['verdict'] == 'flag') != substantive: return invalid('inconsistent_review_verdict')
    return {**review, 'valid': True, 'reasons': []}


def check_temporal_arithmetic(anchor, offset_minutes, proposed):

    if not isinstance(anchor, str) or not isinstance(proposed, str) or type(offset_minutes) is not int:
        return {'status': 'unresolved', 'reason': 'explicit_anchor_offset_required'}
    try:
        start = datetime.fromisoformat(anchor.replace('Z', '+00:00'))
        target = datetime.fromisoformat(proposed.replace('Z', '+00:00'))
    except ValueError: return {'status': 'unresolved', 'reason': 'invalid_iso_datetime'}
    if start.tzinfo is None or target.tzinfo is None:
        return {'status': 'unresolved', 'reason': 'explicit_timezone_required'}
    expected = start + timedelta(minutes=offset_minutes)
    return {'status': 'supported' if expected == target else 'contradicted', 'expected': expected.isoformat(),
            'limitation': 'arithmetic_only_reference_and_direction_require_semantic_review'}
