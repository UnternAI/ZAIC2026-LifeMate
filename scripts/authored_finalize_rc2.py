from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from modules.datagen.sft.episodes import write_text

DERIVED = ('rows/sft_rc2.jsonl', 'rows/sft_masked.jsonl',
           'reports/regrade_rc2.json', 'reports/regrade_rc2_verdicts.jsonl')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finalize(root: Path):
    root = root.resolve()
    listing = root / 'MANIFEST.sha256'
    entries = {}
    for line in listing.read_text().splitlines():
        sha, rel = line.split('  ', 1)
        path = root / rel
        if not path.resolve().is_relative_to(root) or rel == 'MANIFEST.sha256':
            raise ValueError(f'unsafe manifest path: {rel}')
        if rel not in DERIVED and digest(path) != sha:
            raise ValueError(f'checksum mismatch: {rel}')
        entries[rel] = sha
    if not (root / DERIVED[0]).is_file():
        raise ValueError('missing recommended rows/sft_rc2.jsonl')
    pending, counts = {}, {}
    for rel in DERIVED[:2]:
        path = root / rel
        if not path.is_file():
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        for row in rows:
            group = row.get('group', '')
            for name in ('action_only', 'response_only'):
                if group.endswith('_' + name):
                    row['group'] = name
        pending[rel] = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
        counts[rel] = dict(Counter(row['group'] for row in rows))
    report_path = root / 'reports/regrade_rc2.json'
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        for rel, groups in counts.items():
            if rel in report.get('files', {}):
                report['files'][rel]['groups'] = groups
        pending['reports/regrade_rc2.json'] = json.dumps(report, ensure_ascii=False, indent=1) + '\n'
    for rel, content in pending.items():
        write_text(root / rel, content)
    for rel in DERIVED:
        if (root / rel).is_file():
            entries[rel] = digest(root / rel)
    write_text(listing, ''.join(f'{sha}  {rel}\n' for rel, sha in sorted(entries.items())))
    return {'groups': counts, 'manifest_entries': len(entries), 'training_status_changed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(finalize(args.export), ensure_ascii=False))


if __name__ == '__main__':
    main()
