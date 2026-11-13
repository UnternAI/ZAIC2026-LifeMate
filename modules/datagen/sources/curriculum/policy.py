from collections.abc import Mapping
from collections.abc import Set
from dataclasses import dataclass
from typing import Literal
import unicodedata


@dataclass(frozen=True)
class DataKind:
    name: str
    behaviour: Literal["act", "ask", "read_only", "empty"]
    reads: int
    writes: int
    ask_kind: Literal["missing_value", "ambiguous_ref", "not_found"] | None = None
    provenance: frozenset[str] = frozenset()
    phenomena: frozenset[str] = frozenset()


PHENOMENA = {kind.name: kind.phenomena for kind in BATCH}


def spoken_workflow_value(value: str) -> str:

    return " ".join(unicodedata.normalize("NFC", value).lower().split())


def completion_issue(name, calls, effects):

    if name not in {"commit", "prepare"}:
        return None

    writes = [call for call in calls if effects[call.tool].kind not in {"list", "get"}]
    count = 2 if name == "commit" else 1
    if len(writes) != count or effects[writes[0].tool].kind != "create":
        return "prepare_write"

    draft = effects[writes[0].tool]
    terminals = {
        tool
        for tool, effect in effects.items()
        if effect.kind == "patch"
        and effect.collection == draft.collection
        and any(field in effect.field_map for field in effect.require)
    }
    if name == "prepare":
        return None if terminals else "no_terminal_tool"

    terminal = writes[1]
    if terminal.tool not in terminals:
        return "terminal_transition"
    ref = terminal.args.get(effects[terminal.tool].id_param)
    if ref is None or ref.kind != "result" or ref.step != calls.index(writes[0]):
        return "commit_binding"
    return None


def paired_errors(
    baseline: Mapping[str, Set[str]], candidate: Mapping[str, Set[str]]
) -> dict:

    if not baseline or baseline.keys() != candidate.keys():
        raise ValueError("paired evaluation requires the same nonempty case IDs")
    counts: dict[str, dict[str, int]] = {}
    for case_id, before in baseline.items():
        after = candidate[case_id]
        for error in sorted(before | after):
            row = counts.setdefault(
                error, {"before": 0, "after": 0, "fixed": 0, "introduced": 0}
            )
            row["before"] += error in before
            row["after"] += error in after
            row["fixed"] += error in before and error not in after
            row["introduced"] += error in after and error not in before
    return counts
