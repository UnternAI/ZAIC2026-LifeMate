from __future__ import annotations

import collections
import re

from modules.datagen.checks.thinking.fidelity import _norm
from modules.datagen.checks.thinking.fidelity import is_fuzzy
from modules.datagen.checks.thinking.hint_leak import check_hint_leak
from modules.datagen.checks.thinking.language import check_language
from modules.datagen.checks.thinking.temporal import check_temporal
from modules.datagen.sft.rows import action_call
from modules.datagen.sft.rows import split
from modules.datagen.sft.rows import tool_specs


REMOVED_TOOL_RE = re.compile(r"speech[._]verify", re.I)


def row_findings(row: dict) -> list[str]:

    sp = split(row)
    if sp is None:
        return []
    prompt, thinking, action = sp
    out = []
    if thinking and check_language(thinking).status.value == "fail":
        out.append("thinking_language")
    if thinking and check_hint_leak(thinking, prompt).status.value == "fail":
        out.append("hint_leak")
    if REMOVED_TOOL_RE.search(thinking or ""):
        out.append("removed_tool_mention")
    specs = tool_specs(prompt)
    call = action_call(action, specs)
    if call is None:
        return out
    name, args = call
    spec = specs.get(name) or {}
    think = _norm(thinking)
    quoted = QUOTE_RE.findall(thinking)
    for k, v in args.items():
        if (
            isinstance(v, str)
            and is_fuzzy(spec, k)
            and _norm(v)
            and _norm(v) not in think
        ):
            out.append(
                "freetext_conflict" if quoted else "note: free text not written out"
            )
            break
    props = (spec.get("parameters") or {}).get("properties") or {}
    if (
        name.endswith("create_event")
        and "start" in args
        and "end" not in args
        and "end" in props
    ):
        out.append("calendar_no_end")
    chk = check_temporal(prompt, thinking, args)
    if chk.applicable and chk.status.value != "pass":
        out.append("temporal_unverified")
    return out
