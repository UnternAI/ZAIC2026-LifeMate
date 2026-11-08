from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path


def typed_equal(a, b):
    if type(a) is not type(b): return False
    if isinstance(a, dict): return a.keys() == b.keys() and all(typed_equal(a[k], b[k]) for k in a)
    if isinstance(a, list): return len(a) == len(b) and all(typed_equal(x, y) for x, y in zip(a, b))
    return a == b


def decision_shape(value):
    return (isinstance(value, dict) and set(value) == {'kind', 'name', 'arguments'}
        and isinstance(value['arguments'], dict)
        and ((value['kind'] == 'call' and isinstance(value['name'], str))
             or (value['kind'] == 'stop' and value['name'] is None and value['arguments'] == {})))


def metric(numerator, denominator):
    return {'numerator': numerator, 'denominator': denominator,
            'rate': numerator / denominator if denominator else None}


def distribution(values):
    values = sorted(v for v in values if type(v) in (int, float) and math.isfinite(v))
    def quantile(q): return values[max(0, math.ceil(len(values) * q) - 1)] if values else None
    return {'count': len(values), 'p50': quantile(.5), 'p95': quantile(.95), 'max': max(values) if values else None}


def _bound(first, attempt):
    return (first.get('status') in ('confirmed', 'failed') and attempt.get('status') == first.get('status')
            and all(isinstance(first.get(k), str) and len(first[k]) == 64
                    and first[k] == attempt.get(k) for k in ('request_sha256', 'response_sha256')))


if __name__ == '__main__': main()
