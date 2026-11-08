import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import benchmark as bench


def integer(value):
    return value if type(value) is int and value >= 0 else None


def breakdown(usage):
    usage = usage if isinstance(usage, dict) else {}
    prompt = integer(usage.get('prompt_tokens'))
    completion = integer(usage.get('completion_tokens'))
    total = integer(usage.get('total_tokens'))
    cache_details = usage.get('prompt_tokens_details')
    cached = integer(cache_details.get('cached_tokens')) if isinstance(cache_details, dict) else None
    nested = usage.get('completion_tokens_details')
    nested_reason = integer(nested.get('reasoning_tokens')) if isinstance(nested, dict) else None
    flat_reason = integer(usage.get('reasoning_tokens'))
    sources = []
    if flat_reason is not None:
        sources.append('usage.reasoning_tokens')
    if nested_reason is not None:
        sources.append('usage.completion_tokens_details.reasoning_tokens')
    conflicting = flat_reason is not None and nested_reason is not None and flat_reason != nested_reason
    reasoning = None if conflicting else flat_reason if flat_reason is not None else nested_reason
    if completion is not None and reasoning is not None and reasoning > completion:
        reasoning = None
        conflicting = True
    if prompt is not None and cached is not None and cached > prompt:
        cached = None
    visible = completion - reasoning if completion is not None and reasoning is not None else None
    return {'input_tokens': prompt, 'cached_input_tokens': cached,
            'output_tokens_including_reasoning': completion, 'reasoning_tokens': reasoning,
            'non_reasoning_output_tokens': visible, 'provider_total_tokens': total,
            'total_equals_input_plus_output': total == prompt + completion
                if None not in (total, prompt, completion) else None,
            'reasoning_count_sources': sources, 'reasoning_count_conflict': conflicting}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.resolve().relative_to((bench.ROOT / 'outputs').resolve())
    result = build_report(args.out)
    print(json.dumps({'api_requests': result['api_requests'], 'run_status': result['run_status'],
                      'report': str(args.out / 'TOKENS.md')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
