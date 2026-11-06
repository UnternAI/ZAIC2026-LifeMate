from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path


def _jsonl(path):
    with open(path, encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _first_call(response):
    try:
        calls = response['choices'][0]['message'].get('tool_calls') or []
    except (KeyError, IndexError, TypeError):
        return 'no_response'
    if not calls:
        return 'no_call'
    f = calls[0]['function']
    return f"{f['name']} {f.get('arguments')}"


def _schema(tools, gold):
    name = gold.get('name', '') if isinstance(gold, dict) else ''
    for tool in tools:
        fn = tool.get('function', tool)
        if fn.get('name') == name:
            params = fn.get('parameters', {})
            req = set(params.get('required', []))
            props = list(params.get('properties', {}))
            return f"required={sorted(req)} optional={[p for p in props if p not in req]}"
    return 'tool not in catalog view'


if __name__ == '__main__':
    main()
