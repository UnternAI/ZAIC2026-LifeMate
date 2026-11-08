import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re

import benchmark as bench
import suite


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reasoning_text(message):
    fields = [(name, message[name]) for name in ('reasoning_content', 'reasoning')
              if isinstance(message.get(name), str) and message[name].strip()]
    if not fields:
        return None, None, False
    if len({value for _, value in fields}) > 1:
        return None, None, True
    return fields[0][1], '+'.join(name for name, _ in fields), False


def solver_prefix_valid(messages):
    try:
        if messages[0]['role'] != 'system' or messages[1]['role'] != 'user':
            return False
        packet = json.loads(messages[1]['content'])
        return isinstance(packet, dict) and set(packet) == {'context', 'catalog', 'utterance'}
    except (KeyError, IndexError, TypeError, ValueError):
        return False


def solve_filter(content, has_reasoning, before_terminal, logged_calls, call_index,
                 episode_verified, prefix_valid, response_ok, valid_ask):
    reasons = []
    if not has_reasoning:
        reasons.append('reasoning_text_missing')
    if not before_terminal:
        reasons.append('after_terminal_decision')
    if not episode_verified:
        reasons.append('episode_not_automatically_matched')
    if not prefix_valid:
        reasons.append('unexpected_solver_input_packet')
    if not response_ok:
        reasons.append('response_not_validated')
    try:
        decision = json.loads(content)
    except (TypeError, ValueError):
        decision = None
    is_stop = decision == {'done': True}
    is_call = (isinstance(decision, dict) and set(decision) == {'name', 'arguments'} and
               call_index < len(logged_calls) and decision == logged_calls[call_index])
    if not (is_stop or is_call):
        reasons.append('decision_not_bound_to_logged_trace')
    if is_stop and call_index != len(logged_calls):
        reasons.append('stop_before_logged_calls_complete')
    terminal = is_stop or bool(is_call and valid_ask)
    return {'draft_candidate': not reasons, 'exclusion_reasons': reasons,
            'matches_logged_call': bool(is_call), 'terminal': terminal}


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='Existing run directory; creates its reasoning/ child')
    args = parser.parse_args()
    args.out.resolve().relative_to((bench.ROOT / 'outputs').resolve())
    report = export(args.out)
    print(json.dumps({'source_records': report['source_records'], 'api_requests': 0,
                      'models': report['models'], 'eligible_for_training': False}, ensure_ascii=False, indent=2))
