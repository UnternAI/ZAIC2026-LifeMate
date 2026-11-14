from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from authored_action_only_rows import split_row

TOOLS = re.compile(r"<tools>\n(.*?)\n</tools>", re.S)

PARAM = re.compile(r"<parameter=([^>\n]+)>\n.*?\n</parameter>\n", re.S)

STOCK_CLOSING = re.compile(r"^(?:nothing|no (?:other|further|more))\b.*\bremains?\b|^all (?:parts|tasks) .*\b(?:are|is) done\b")
STOCK_KEY = "nothing remains (stock ending)"

DOUBLE_PERIOD = re.compile(r'(?<!\.)\.\.(?=", "parameters": \{)')

REPLY_KINDS = ("stop", "no_call")
REPLY_MARK, REPLY_END = "\n</think>\n\n", "<|im_end|>"
REPLY_SOURCE = "teacher_reply_pass"


def is_masked(row: dict) -> bool:

    segments = row["segments"]
    return (len(segments) == 3 and [s[1] for s in segments] == [0, 0, 1]
            and segments[0][0].endswith("<think>\n") and segments[1][0] == "\n</think>"
            and segments[2][0].startswith("\n\n"))


def filled_row(row: dict, thinking: str, group: str | None) -> dict:

    if not group:
        raise ValueError(f"{row['key']}: cannot restore full group; export manifest rows.group is missing")
    prompt, close, action = row["segments"]
    return {**row, "group": group, "segments": [list(prompt), [thinking + close[0] + action[0], action[1]]]}


def single_period(prompt: str) -> tuple[str, int]:

    found = TOOLS.search(prompt)
    if not found:
        return prompt, 0
    block, n = DOUBLE_PERIOD.subn(".", found.group(1))
    return prompt[: found.start(1)] + block + prompt[found.end(1) :], n


def schema_order(prompt: str) -> dict[str, list[str]]:

    found = TOOLS.search(prompt)
    out: dict[str, list[str]] = {}
    for line in found.group(1).splitlines() if found else ():
        if line.strip():
            fn = json.loads(line).get("function") or {}
            out[fn.get("name", "")] = list(((fn.get("parameters") or {}).get("properties")) or {})
    return out


def reorder_calls(text: str, order: dict[str, list[str]], by: str = "schema") -> tuple[str, int]:

    changed = 0

    def fix(m: re.Match) -> str:
        nonlocal changed
        head, name, body, tail = m.group(1), m.group(2).strip(), m.group(3), m.group(4)
        blocks = [(p.group(1), p.group(0)) for p in PARAM.finditer(body)]
        if "".join(b for _, b in blocks) != body or (by == "schema" and name not in order):
            return m.group(0)
        if by == "sorted":
            ranked = sorted(enumerate(blocks), key=lambda x: (x[1][0], x[0]))
        else:
            props = order[name]
            ranked = sorted(enumerate(blocks), key=lambda x: (props.index(x[1][0]) if x[1][0] in props else len(props), x[0]))
        new = "".join(b for _, (_, b) in ranked)
        changed += new != body
        return head + new + tail

    return CALL.sub(fix, text), changed


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def read_replies(paths: list[Path]) -> tuple[dict[str, dict], set[str], dict[str, int]]:

    usable: dict[str, dict] = {}
    seen: set[str] = set()
    counts = {"records": 0, "pass_records": 0}
    for path in paths:
        for rec in read(Path(path)):
            counts["records"] += 1
            if not rec.get("row_id"):
                continue
            seen.add(str(rec["row_id"]))
            if rec.get("status") == "pass":
                counts["pass_records"] += 1
                if isinstance(rec.get("reply"), str) and rec["reply"].strip():
                    usable[str(rec["row_id"])] = rec
    return usable, seen, counts


def reply_span(row: dict) -> tuple[int, int, int] | None:

    trained = [i for i, (_, flag) in enumerate(row["segments"]) if flag]
    if not trained:
        return None
    text = row["segments"][trained[-1]][0]
    mark, end = text.rfind(REPLY_MARK), text.rfind(REPLY_END)
    if mark < 0 or end < mark + len(REPLY_MARK):
        return None
    return trained[-1], mark + len(REPLY_MARK), end


def substitute_reply(row: dict, record: dict) -> tuple[dict, str]:

    if hashlib.sha1(row["segments"][0][0].encode("utf-8")).hexdigest() != str(record.get("prompt_sha1") or "").lower():
        return row, "prompt_mismatch"
    span = reply_span(row)
    if span is None:
        return row, "no_marker"
    i, start, end = span
    text = row["segments"][i][0]
    if text[start:end] != str(record.get("old_reply") or "").strip():
        return row, "old_reply_mismatch"
    if any(mark in record["reply"] for mark in ("</think>", "<think", "<|", "|>")):
        return row, "bad_reply"
    segments = [list(s) for s in row["segments"]]
    segments[i][0] = text[:start] + record["reply"].strip() + text[end:]
    return {**row, "segments": segments}, "substituted"


def apply_sources(
    rows: list[dict], replies: list[Path] | None, thinking: list[Path] | None, *,
    native_keys: set[str] | None = None, full_group: str | None = None, pass_group: str | None = None,
) -> tuple:

    original = rows
    reply_report = reply_sources = thinking_report = thinking_sources = None
    if replies:
        rows, reply_report, reply_sources = apply_replies(rows, replies)
    if thinking is not None:
        fresh, thinking_report, thinking_sources = apply_thinking(
            original, thinking, native_keys=native_keys, full_group=full_group, pass_group=pass_group,
        )
        merged = []
        reply_sources = reply_sources or {}
        for row, replacement in zip(rows, fresh):
            rid = str(row.get("key") or row["id"])
            if thinking_sources[rid] == "teacher_think_pass":
                merged.append(replacement)
                if row["behaviour"] in REPLY_KINDS:
                    reply_sources[rid] = "teacher_think_pass"
            elif thinking_sources[rid] == "teacher_native" or is_masked(replacement):
                merged.append(row)
            else:

                _, mark, action = row["segments"][-1][0].partition(REPLY_MARK)
                merged.append({**replacement, "segments": [replacement["segments"][0], [mark + action, 1]]})
        rows = merged
    return rows, reply_report, reply_sources, thinking_report, thinking_sources


def closing_key_of(verdict: dict) -> str:

    return STOCK_KEY if STOCK_CLOSING.search(verdict["closing"]) else verdict["closing"]


def quota_not_met(closings: dict) -> list[str]:

    return [kind for kind, r in closings.items() if isinstance(r, dict) and r.get("quota_met") is False
            and any(c["maskable"] for c in r.get("closings_over_quota_after", ()))]


def verdict_lines(verdicts: list[dict], masked_keys: set[str], sources: dict[str, str] | None = None) -> str:

    lines = []
    for v in verdicts:
        extra = {"reply_source": sources.get(v["key"], "constant")} if sources is not None and v["kind"] in REPLY_KINDS else {}
        lines.append(json.dumps({**v, "masked": v["key"] in masked_keys, **extra}, ensure_ascii=False) + "\n")
    return "".join(lines)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
