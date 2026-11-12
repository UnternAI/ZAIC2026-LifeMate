from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import Counter
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.datagen.checks.episode.request import parse_ungrounded_message


CALL_DIFF_CAUSES = ("suspect_gold", "args_differ_state_match")
OUTCOME_GATES = frozenset(
    {"STATE_HASH", "LB_SCORE", "WRITE_MATCH", "NO_EXTRA_WRITE", "EXTRA_WRITE_ARGS", "TERMINAL", "ASK_SHAPE",
     "GOAL_AND_TERMINAL"}
)
RESULT_GATES = frozenset({"STATE_HASH", "LB_SCORE", "WRITE_MATCH", "TERMINAL"})
EXECUTED_TERMINALS = ("stop", "ask")
PROCESS_GATES = frozenset(
    {"CLOSING", "CALC", "PROVENANCE", "VALUE_PROVENANCE", "READ_COVER", "EXTRA_READS", "REASONING_CAUSAL"}
)
SOLVER_CALL_REJECTED = re.compile(r"(^|:)(SCHEMA_VALID|SCHEMA|EXECUTION)(:|$)|schema_reject")
UNSOLVABLE_PREFLIGHT = frozenset(
    {("ASR_SURVIVAL", "asr_unrecoverable"), ("REFERENCE_MATCH", "asr_reference_changed_or_unresolved")}
)
INFRA_REASON = re.compile(r"^(exception:|halt:|provider_fatal|delivery_or_completion_uncertain)")

CANDIDATE = "candidate_requires_release_evidence"
PAIR = "pair_partner_not_accepted"
UNIT_REASON = re.compile(r"^(?P<unit>[\w-]+(?::\d+)?\.(?:text|asr)):(?P<rest>.+)$")
HINT_CAUSES = ("solver_error", "unknown")


@dataclass(frozen=True)
class Reason:


    stage: str
    gate: str
    code: str
    raw: str


def ro(db: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
    con.row_factory = sqlite3.Row
    return con


def blob(run: Path, sha: str | None) -> dict | None:
    if not sha:
        return None
    p = run / "blobs" / sha[:2] / sha
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def executed(attempts: list[sqlite3.Row]) -> list[sqlite3.Row]:

    return [a for a in attempts if a["terminal"] in EXECUTED_TERMINALS and a["final_hash"]]


def _call_key(call: dict) -> str:
    return json.dumps({"name": call.get("name"), "arguments": call.get("arguments")}, sort_keys=True,
                      ensure_ascii=False)


def call_diff(gold_calls: list[dict], solver_calls: list[dict]) -> dict:

    g, s = Counter(map(_call_key, gold_calls)), Counter(map(_call_key, solver_calls))
    return {"gold_only": [json.loads(k) for k in (g - s).elements()],
            "solver_only": [json.loads(k) for k in (s - g).elements()]}


def cell_features(cell_key: str | None) -> dict:

    parts = (cell_key or "").split(".")
    if len(parts) != 9:
        return {"behaviour": None, "ask_kind": None, "planned_calls": None, "multi_app": None,
                "self_correction": None}
    b, r, w, _, _, h, m, a, _ = parts
    return {
        "behaviour": b,
        "ask_kind": a[1:] if a[1:] != "-" else None,
        "planned_calls": int(r[1:]) + int(w[1:]) if r[1:].isdigit() and w[1:].isdigit() else None,
        "multi_app": m == "m1",
        "self_correction": h[1:] == "self_correction",
    }


def slot_outcome(row: sqlite3.Row, fields: dict) -> tuple[str, list[str]]:

    if row["status"] != "done":
        return "in_progress", []
    reasons = json.loads(row["reasons"]) if row["reasons"] else []
    native = fields.get("native_outcome") or {}
    if row["disposition"] == "blocked_infra" and CANDIDATE in reasons:
        return "accepted", [r for r in reasons if r != CANDIDATE]
    if native.get("disposition") == "accepted":
        return "accepted", native.get("reasons") or reasons
    return row["disposition"] or "unknown", reasons


def _json(text: str) -> dict:
    try:
        o = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return o if isinstance(o, dict) else {}


def ungrounded_issues(run: Path, slots: dict[str, str]) -> list[dict]:

    out = []
    for (value,) in ro(run / "ledger.sqlite").execute(
        "SELECT value FROM meta WHERE key LIKE 'author_receipt:%' AND value LIKE '%free_text_ungrounded%'"
    ):
        p = json.loads(value)["payload"]
        plan_id = p["scope"].split("/")[0]
        for i in p["issues"]:
            if i["code"] != "free_text_ungrounded":
                continue
            parsed = parse_ungrounded_message(i["message"]) or {"raw_message": i["message"]}
            out.append({"run": run.name, "slot": slots.get(plan_id, plan_id), "scope": p["scope"],
                        "round": p["round_index"], "round_status": p["status"], "where": i.get("where"), **parsed,
                        "utterances": writer_variants(run, p.get("last_writer_logical_key"))})
    return out


def curriculum_hints(rows: list[dict]) -> dict:

    decided = [r for r in rows if r["disposition"] not in ("in_progress",) and r["behaviour"]]
    hard = [r for r in decided if r["cause"] in HINT_CAUSES]
    hints = []
    for feat in HINT_FEATURES:
        allc, hardc = Counter(r[feat] for r in decided), Counter(r[feat] for r in hard)
        for value, n in hardc.items():
            share_hard, share_all = n / len(hard), allc[value] / len(decided)
            if share_hard > share_all:
                hints.append({"feature": feat, "value": value, "count": n, "total": allc[value],
                              "share_failed": round(share_hard, 3), "share_all": round(share_all, 3),
                              "lift": round(share_hard / share_all, 2)})
    hints.sort(key=lambda h: (-h["lift"], -h["count"]))
    return {"causes": list(HINT_CAUSES), "rows_decided": len(decided), "rows_failed": len(hard),
            "over_represented": hints}


def _table(head: list[str], body: list[list[Any]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + [
        "| " + " | ".join(str(c) for c in row) + " |" for row in body]


def _norm_code(f: dict) -> str:
    code = re.sub(r"(write_\d+_(?:mismatch|unmatched)|extra_write|read_missing|write_not_named):.*", r"\1",
                  f["code"])
    code = re.sub(r"@r\d+$|:call_\d+\.\w+$|:\d+$", "", code)
    code = re.sub(r"^(unsupported_value|uncited_value):.*", r"\1", code)
    return f"{f['stage']}/{f['gate']}:{code}".rstrip(":")


if __name__ == "__main__":
    main()
