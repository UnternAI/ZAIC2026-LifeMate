from __future__ import annotations
import json
import re
from .causal import audit_input,verify_causal
from .dependencies import dependency_report,_ids
from .export import native_checks,export_rows
from .lineage import verify_lineage
from .native_protocol import extract_turn,attach_results
from api_pipeline.store import digest


def initial_known_ids(record,turns):
    known={v for _,v in _ids({'context':record.get('context',{}),'history':record.get('history',[])})}
    visible=json.dumps(turns[0]['prefix'],ensure_ascii=False) if turns else json.dumps(record.get('audio_text',''),ensure_ascii=False)
    candidates={v for _,v in _ids({'state':record.get('state',{}),'results':[t['tool_results'] for t in turns]})}
    for value in candidates:
        if re.search(r'(?<!\w)'+re.escape(str(value))+r'(?!\w)',visible):known.add(value)
    return known
