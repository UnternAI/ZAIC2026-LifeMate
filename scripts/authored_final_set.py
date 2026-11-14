from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

ASK = "sys.ask_missing_info"
MASK_GROUPS = ("action_only", "response_only")

ID_HEAD = "authored_"
DROP_REASON = "masked call rows whose time was computed"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path: Path) -> list[str]:
    return [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def gap_report():

    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import authored_gap_report

    return authored_gap_report


def read_selection(path: Path, name: str) -> tuple[list[tuple[str, str]], list[str]]:

    entries: list[tuple[str, str]] = []
    problems: list[str] = []
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        if text.startswith("{"):
            try:
                doc = json.loads(text)
            except json.JSONDecodeError:
                problems.append(f"{path.name} line {n}: not JSON")
                continue
            if not isinstance(doc, dict) or doc.get("set") not in (None, name):
                if not isinstance(doc, dict):
                    problems.append(f"{path.name} line {n}: not a JSON object")
                continue
            if doc.get("case_id"):
                entries.append(("case_id", str(doc["case_id"])))
            elif doc.get("id"):
                entries.append(("id", str(doc["id"])))
            else:
                problems.append(f"{path.name} line {n}: no id or case_id")
        elif re.search(r"\s", text):
            problems.append(f"{path.name} line {n}: expected one id per line or a JSON line")
        else:
            entries.append(("either", text))
    return entries, problems


def read_keys(path: Path) -> tuple[set[str], list[str]]:

    keys: set[str] = set()
    problems: list[str] = []
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        if re.search(r"\s", text):
            problems.append(f"{path.name} line {n}: expected one row key per line")
        else:
            keys.add(text)
    return keys, problems


def read_e4(path: Path) -> tuple[dict, dict, list[str]]:

    by_case: dict[tuple[str, str], bool | None] = {}
    by_id: dict[tuple[str, str], bool | None] = {}
    problems: list[str] = []
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            doc = json.loads(raw)
        except json.JSONDecodeError:
            problems.append(f"{path.name} line {n}: not JSON")
            continue
        ident = (doc.get("case_id") or doc.get("id")) if isinstance(doc, dict) else None
        if not (isinstance(doc, dict) and isinstance(doc.get("set"), str) and ident and "pass" in doc
                and (doc["pass"] is None or isinstance(doc["pass"], bool))):
            problems.append(f"{path.name} line {n}: needs set, case_id (or id) and a boolean pass")
            continue
        table = by_case if doc.get("case_id") else by_id
        key = (doc["set"], str(ident))
        if key in table and table[key] != doc["pass"]:
            problems.append(f"{path.name} line {n}: {key[0]} {ident} is listed with two different pass values")
        table[key] = doc["pass"]
    return by_case, by_id, problems


def session_kinds(rows_file: Path, catalog: dict) -> dict[str, str]:

    gr = gap_report()
    return {skey: gr.session_kind(rows, catalog) for skey, rows in gr.Scan(rows_file).sessions().items()}


def tally(values) -> dict[str, int]:

    return dict(Counter("null" if v is None else str(v).lower() if isinstance(v, bool) else str(v) for v in values))


def e4_of(e4: tuple, name: str, case: str, ident: str) -> bool | None:

    by_case, by_id = e4[0], e4[1]
    return by_case[(name, case)] if (name, case) in by_case else by_id.get((name, ident))


def by_set_counts(items: list[dict], field: str, names: list[str], order: list[str] | None = None) -> dict:

    def one(values) -> dict[str, int]:
        got = tally(values)
        head = {k: got.pop(k, 0) for k in order or ()}
        return {**head, **dict(sorted(got.items()))}

    return {"all": one(x[field] for x in items), "by_set": {n: one(x[field] for x in items if x["set"] == n) for n in names}}


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
