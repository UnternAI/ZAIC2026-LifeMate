from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
from .run_rounds import OUT


def build(round_dir, check_name):
    round_dir = Path(round_dir)
    check = round_dir/check_name
    out = round_dir/'handoff'
    out.mkdir(exist_ok=True)
    for name in ('thinking.jsonl', 'summary.json', 'checked.jsonl'):
        shutil.copy2(check/name, out/name)
    shutil.copy2(round_dir/'build_meta.json', out/'build_meta.json')
    refs = {r['key']: r for r in map(json.loads, (round_dir/'reference.jsonl').read_text(encoding='utf-8').splitlines())}
    kept = {r['key']: r for r in map(json.loads, (out/'thinking.jsonl').read_text(encoding='utf-8').splitlines())}

    queues, usage, served = {}, {}, {}
    for queue in sorted((round_dir/'attempts').iterdir()):
        if not (queue/'plan.json').exists():
            continue
        plan = json.loads((queue/'plan.json').read_text())
        queues[queue.name] = plan
        ledger_dir = out/'ledgers'/queue.name
        ledger_dir.mkdir(parents=True, exist_ok=True)
        for name in ('plan.json', 'attempts.json', 'run_state.json', 'generation_pins.json'):
            if (queue/name).exists():
                shutil.copy2(queue/name, ledger_dir/name)
        totals = Counter()
        for response in (queue/'raw').glob('*/response.json'):
            data = json.loads(response.read_text(encoding='utf-8'))
            u = data.get('usage') or {}
            totals['prompt_tokens'] += u.get('prompt_tokens') or 0
            totals['completion_tokens'] += u.get('completion_tokens') or 0
            totals['responses'] += 1
            served[(plan['attempt'], response.parent.name)] = (queue.name, data.get('model'))
        usage[queue.name] = dict(totals)

    table = defaultdict(lambda: Counter())
    sources = Counter()
    for key, ref in refs.items():
        status = 'not_passed' if key not in kept else ('round0' if kept[key]['attempt'] == 0 else 'resample')
        table['behaviour:' + ref['behaviour']][status] += 1
        table['kind:' + ref['kind']][status] += 1
        table['total'][status] += 1
        if key in kept:
            queue, model = served.get((kept[key]['attempt'], key), ('unknown', 'unknown'))
            sources[f'{model} via {queue}'] += 1
    report = {'check': check_name, 'pass_table': {k: dict(v) for k, v in sorted(table.items())},
              'kept_thinking_sources': dict(sources), 'token_usage_by_queue': usage,
              'queues': {k: {'attempt': v['attempt'], 'model': v.get('model'), 'extra': v.get('extra'),
                             'keys': len(v['keys'])} for k, v in queues.items()},
              'total_tokens': {k: sum(u.get(k, 0) for u in usage.values()) for k in ('prompt_tokens', 'completion_tokens', 'responses')}}
    (out/'handoff_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--round', default='round0'); p.add_argument('--check', required=True)
    a = p.parse_args()
    print(json.dumps(build(OUT/a.round, a.check), ensure_ascii=False, indent=1))
