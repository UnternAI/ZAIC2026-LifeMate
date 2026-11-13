from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.datagen.checks.teacher import TeacherSelectionReference
from modules.datagen.checks.teacher import grade_teacher_response
from modules.datagen.contracts.jobs import JobPacket


def load_inputs(folder: Path):

    packets = {p.stem: JobPacket.model_validate_json(p.read_bytes()) for p in (folder / "packets").glob("*.json")}
    refs = {
        r["key"]: TeacherSelectionReference.model_validate(r)
        for r in (json.loads(x) for x in (folder / "references.jsonl").read_text("utf-8").splitlines() if x.strip())
    }
    if set(packets) != set(refs):
        raise ValueError("packets and references must cover the same keys")
    return packets, refs


def regrade(run: Path, inputs: Path) -> dict:
    packets, refs = load_inputs(inputs)
    rows = [json.loads(line) for line in (run / 'attempts.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    stored_ok, new_ok = collections.defaultdict(bool), collections.defaultdict(bool)
    flips, graded, other, others = [], 0, 0, []
    for row in rows:
        key = row['key']
        if row.get('error') or not row.get('response'):
            continue
        message = ((row['response'].get('choices') or [{}])[0].get('message')) or {}
        parsed = {'content': message.get('content') or None, 'reasoning_content': row.get('reasoning') or '',
                  'tool_calls': row.get('action') or []}
        verdict = grade_teacher_response(tools=packets[key].tools, messages=packets[key].messages, reference=refs[key],
                                         parsed_output=parsed)
        graded += 1
        stored_ok[key] |= bool(row['match_gold'])
        new_ok[key] |= verdict.passed
        if verdict.passed != bool(row['match_gold']) or list(verdict.reasons) != list(row['reasons']):
            if [r for r in row['reasons'] if r != 'hint_leak'] != list(verdict.reasons) or \
                    bool(row['match_gold']) != verdict.passed:
                others.append({'key': key, 'attempt': row['attempt'], 'stored': row['reasons'], 'now': list(verdict.reasons)})
                other += 1
            flips.append({'key': key, 'attempt': row['attempt'], 'stored': row['reasons'], 'now': list(verdict.reasons)})
    return {'run': str(run), 'attempts': len(rows), 'graded': graded, 'steps': len(refs),
            'steps_passed_stored': sum(stored_ok.values()), 'steps_passed_now': sum(new_ok.values()),
            'attempt_verdict_changes': len(flips), 'changes_not_only_hint_leak_removed': other, 'changes_sample': flips[:5], 'other_changes': others[:30]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--inputs', type=Path, required=True)
    a = p.parse_args(argv)
    print(json.dumps(regrade(a.run, a.inputs), ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
