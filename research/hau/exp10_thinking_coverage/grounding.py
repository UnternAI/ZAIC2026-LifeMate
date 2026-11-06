from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from .phase1 import OUT, _jsonl

ID = re.compile(r'\b[a-z]{1,8}_\d{1,6}\b')
DOTTED = re.compile(r'\b([a-z_]+\.[a-z_]+)\b')


def check(row):

    context = json.dumps(row['messages'], ensure_ascii=False) + json.dumps(row['gold'], ensure_ascii=False)
    names = {t['function']['name'] for t in row['tools']}
    apps = {n.split('.')[0] for n in names}
    problems = [f'unseen_id:{i}' for i in sorted(set(ID.findall(row['thinking']))) if i not in context]
    problems += [f'unknown_tool:{t}' for t in sorted(set(DOTTED.findall(row['thinking'])))
                 if t.split('.')[0] in apps and t not in names]
    return problems


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--package', type=Path, default=OUT/'full/student_verify.jsonl')
    a = p.parse_args()
    rows = _jsonl(a.package)
    flagged = {r['key']: check(r) for r in rows}
    flagged = {k: v for k, v in flagged.items() if v}
    report = {'rows': len(rows), 'flagged': len(flagged), 'by_problem': dict(Counter(x.split(':')[0] for v in flagged.values() for x in v)),
              'flagged_keys': sorted(flagged)}
    (a.package.parent/'grounding_report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
