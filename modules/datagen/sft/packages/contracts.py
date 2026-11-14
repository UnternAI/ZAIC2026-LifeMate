from __future__ import annotations
from scripts.authored_final_set import ROW_KEYS, row_issues

TEACHER_GROUPS = {'synth_fable_pass', 'synth_fable_template', 'long_thinking_samples', 'hau_main_pass',
                  'action_only', 'response_only'}


def contract_issues(row: dict, contract: str) -> list[str]:
    if contract == 'authored_final_set':
        return row_issues(row, 'sft_rc2.jsonl')
    if contract != 'teacher_segments_v1':
        return ['unknown row contract']
    if set(row) != set(ROW_KEYS) or row.get('source') != 'authored_fable' or row.get('group') not in TEACHER_GROUPS:
        return ['unknown teacher metadata']


    view = {key: row[key] for key in ROW_KEYS}
    view['source'] = 'authored'
    if view['group'] not in {'action_only', 'response_only'}:
        view['group'] = 'authored_teacher_contract'
    return row_issues(view, 'sft_rc2.jsonl')
