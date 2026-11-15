from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


ASK_TOOL = "sys.ask_missing_info"

TEMPLATE_SHARE = 0.02


MSG = re.compile(r"<\|im_start\|>(system|user|assistant)\n(.*?)(?:<\|im_end\|>|\Z)", re.S)
TOOLS = re.compile(r"<tools>\n(.*?)\n</tools>", re.S)
BLOCK = re.compile(r'<user_speech( turn="history")?>\n(.*?)\n</user_speech>', re.S)
RESPONSE = re.compile(r"<tool_response>\n(.*?)\n</tool_response>", re.S)

PARAM = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)
THINK_PREFIX = re.compile(r"^<think>.*?</think>\s*", re.S)

OPEN_ASSISTANT = "<|im_start|>assistant\n"

RULE_CITE = re.compile(r"\brules?\s+\d+", re.I)
STEP_LANE = re.compile(r":s\d+$")
STEP_RC = re.compile(r"_\d{2}(?=(?:__.*|_v\d+)?$)")
TEXT_TRACK = re.compile(r"(?:^|[:_])text(?:[:_]|$)")


def parse_calls(text: str) -> list[tuple[str, dict]]:
    return [(m.group(1).strip(), {k.strip(): v for k, v in PARAM.findall(m.group(2))}) for m in CALL.finditer(text)]


_TOOLS_CACHE: dict[str, dict] = {}


def parse_tools(system: str) -> dict:
    match = TOOLS.search(system)
    block = match.group(1) if match else ""
    cached = _TOOLS_CACHE.get(block)
    if cached is None:
        cached = {}
        for line in block.split("\n"):
            try:
                fn = json.loads(line)["function"]
            except (ValueError, KeyError, TypeError):
                continue
            cached[fn["name"]] = make_decl(fn)
        if len(_TOOLS_CACHE) > 256:
            _TOOLS_CACHE.clear()
        _TOOLS_CACHE[block] = cached
    return cached


def speech_lines(text: str) -> tuple[bool, list[str]]:

    lines = text.split("\n")
    dual = any(x.startswith("gipformer:") for x in lines) and any(x.startswith("whisper:") for x in lines)
    if dual:
        lines = [re.sub(r"^(?:gipformer|whisper):\s*", "", x) for x in lines]
    return dual, lines


def norm_text(text: str) -> str:
    return " ".join(text.lower().split())


class Scan:


    def __init__(self, path: Path, sources: set[str] | None = None):
        self.path = path
        self.sources = sources
        self.rows: list[Row] = []
        self.decls: dict[str, dict] = {}
        self.result_rows: list[tuple[int, bool, bool | None]] = []
        self.result_fields: set[tuple[str, str]] = set()
        self.bad_results = 0
        self._seen: set[tuple[str, int]] = set()
        self.meta_cases: dict[str, list[dict]] = {}
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    self._row(json.loads(line))


    def _result(self, tool: str | None, text: str) -> None:
        try:
            doc = json.loads(text)
        except ValueError:
            self.bad_results += 1
            return
        if not isinstance(doc, dict):
            return
        for key, value in doc.items():
            if key == "ok":
                continue
            listed = [x for x in value if isinstance(x, dict)] if isinstance(value, list) else []
            for obj in listed + ([value] if isinstance(value, dict) else []):
                if tool:
                    self.result_fields.update((tool, k) for k in obj)
            for obj in listed:
                keys = list(obj)
                self.result_rows.append((len(keys), keys[:1] == ["id"], keys == sorted(keys) if len(keys) >= 3 else None))
            if tool:
                self.result_fields.add((tool, key))

    @property
    def own(self) -> bool:

        return bool(self.rows) and all(r.source == "authored" for r in self.rows)

    def sessions(self) -> dict[str, list[Row]]:
        out: dict[str, list[Row]] = defaultdict(list)
        for row in self.rows:
            out[row.skey].append(row)
        for rows in out.values():
            rows.sort(key=lambda r: r.plen)
        return out


def pct(n: float, d: float) -> float | None:
    return 100.0 * n / d if d else None


def median(values) -> float | None:
    values = list(values)
    return float(statistics.median(values)) if values else None


def is_train(tool: str, cat: dict) -> bool:
    return tool in cat["tools"] and not tool.startswith("sys.")


def names_tool(thinking: str, tool: str) -> bool:

    app, _, method = tool.partition(".")
    return method in thinking or tool in thinking or f"{app}_{method}" in thinking


def measure_masked(S: Scan) -> dict:
    out = {}
    for kind in ("call", "stop"):
        rows = [r for r in S.rows if r.kind == kind]
        out[kind] = {"n": len(rows), "masked": pct(sum(not r.think for r in rows), len(rows))}
    return out


def measure_replies(S: Scan) -> dict:
    replies = [r.reply.strip() for r in S.rows if r.kind in ("stop", "no_call") and r.reply is not None]
    counts = Counter(replies)
    n = len(replies)
    templates = {t for t, c in counts.items() if t == DONE_REPLY or (c >= 2 and c > TEMPLATE_SHARE * n)}
    return {
        "n": n,
        "template": pct(sum(counts[t] for t in templates), n),
        "median_words": median(len(t.split()) for t in replies),
        "top": counts.most_common(8) if S.own else [],
        "templates": sorted(templates) if S.own else [],
    }


def trained_calls(S: Scan):
    for r in S.rows:
        if r.kind == "call" and r.call:
            yield r


def focus_tools(S: Scan, cat: dict, role: str) -> dict[str, dict]:

    if role == "authored":
        return {n: d for n, d in S.decls.items() if n not in cat["tools"]}
    return {n: d for n, d in S.decls.items() if is_train(n, cat)}


_WORDS: set[str] | None = None


def english_piece(piece: str) -> bool:
    words = english_words()
    if not piece or piece.isdigit() or piece in ABBREVIATIONS or piece in words:
        return True
    stems = []
    for suffix, adds in (("ies", ("y",)), ("es", ("", "e")), ("s", ("",)), ("ed", ("", "e")), ("d", ("",)),
                         ("ing", ("", "e"))):
        if piece.endswith(suffix) and len(piece) > len(suffix) + 1:
            stem = piece[: -len(suffix)]
            stems += [stem + a for a in adds]
            if len(stem) > 2 and stem[-1] == stem[-2]:
                stems.append(stem[:-1])
    return any(s in words or s in ABBREVIATIONS for s in stems)


def english_name(name: str) -> bool:
    pieces = [p for p in re.split(r"[_\-]+", name.lower()) if p]
    return bool(pieces) and all(english_piece(p) for p in pieces)


def measure_results(S: Scan) -> dict:
    rows = S.result_rows
    ordered = [r[2] for r in rows if r[2] is not None]
    return {
        "n": len(rows),
        "id_first": pct(sum(r[1] for r in rows), len(rows)),
        "alphabetical": pct(sum(ordered), len(ordered)),
        "fields_median": median(r[0] for r in rows),
    }


def case_type(records: list[dict]) -> str | None:
    final = [r for r in records if str(r.get("turn")) == "final"]
    return str(final[-1].get("realised")) if final else None


def measure_speech(S: Scan) -> dict:
    sessions = S.sessions()

    def recorded(skey: str):
        parts = skey.split(":")
        return S.meta_cases.get(skey) or (S.meta_cases.get(parts[2]) if skey.startswith("datagen:") and len(parts) > 2 else None)

    types = Counter(t for t in (case_type(recorded(k) or []) for k in sessions) if t)
    n = sum(types.values())
    clean = [k for k, rows in sessions.items() if TEXT_TRACK.search(k) and all(r.all_single for r in rows)]
    clean_rows = sum(len(sessions[k]) for k in clean)
    return {
        "recorded": n,
        "types": {t: pct(types[t], n) for t in ("agree", "gip_right", "whisper_right", "neither")} if n else None,
        "clean_variant": pct(len(clean), len(sessions)),
        "clean_variant_rows": pct(clean_rows, len(S.rows)),
    }


def measure_mix(S: Scan) -> dict:
    counts = Counter(r.kind for r in S.rows)
    return {k: pct(counts[k], len(S.rows)) for k in KINDS}


def optional_passed(call: tuple[str, dict], decl: dict) -> bool:
    spec = decl.get(call[0])
    return bool(spec) and any(a not in spec["required"] for a in call[1] if a in spec["params"])


ISO_DATE = re.compile(r"^\d{4}-\d\d-\d\d")


def free_text(value: str, spec: dict, arg: str) -> bool:

    return bool((spec["params"].get(arg) or {}).get("string")) and len(value.split()) >= 4 and not ISO_DATE.match(value.strip())


def measure_labels(S: Scan) -> dict:
    writes = reads = opt = no_read = filt = 0
    free = verbatim = free_all = verbatim_all = 0
    for r in S.rows:
        if r.kind != "call" or not r.call:
            continue
        spec = r.decl.get(r.call[0])
        if not spec or r.call[0].startswith("sys."):
            continue
        args = r.call[1]
        is_write = spec["kind"] == "write"
        for arg, value in args.items():
            if free_text(value, spec, arg):
                copied = any(norm_text(value) in line for line in r.request)
                free_all, verbatim_all = free_all + 1, verbatim_all + copied
                if is_write:
                    free, verbatim = free + 1, verbatim + copied
        if is_write:
            writes += 1
            opt += optional_passed(r.call, r.decl)
            no_read += not any((r.decl.get(p) or {}).get("kind") == "read" for p in r.prior)
        elif spec["kind"] == "read":
            reads += 1
            filt += optional_passed(r.call, r.decl)
    first_writes = first_no_read = 0
    for rows in S.sessions().values():
        first = next((r for r in rows if r.kind == "call" and r.call and (r.decl.get(r.call[0]) or {}).get("kind") == "write"), None)
        if first:
            first_writes += 1
            first_no_read += not any((first.decl.get(p) or {}).get("kind") == "read" for p in first.prior)
    return {
        "writes": writes,
        "reads": reads,
        "optional": pct(opt, writes),
        "verbatim": pct(verbatim, free),
        "free_args": free,
        "verbatim_all_calls": pct(verbatim_all, free_all),
        "free_args_all_calls": free_all,
        "no_read": pct(no_read, writes),
        "no_read_session": pct(first_no_read, first_writes),
        "write_sessions": first_writes,
        "filter": pct(filt, reads),
    }


def session_kind(rows: list[Row], cat: dict) -> str:

    seq = []
    ask_apps: set[str] = set()
    for r in rows:
        if r.kind == "call" and r.call:
            name = r.call[0]
            role = "S" if is_train(name, cat) else "N"
            spec = r.decl.get(name) or {}
            seq.append((role, "w" if spec.get("kind") == "write" else "r", name.split(".")[0]))
        elif r.kind == "ask" and r.call:
            asked = r.call[1].get("tool_name", "")
            if asked and not is_train(asked, cat):
                ask_apps.add(asked.split(".")[0])
    n_apps = {a for role, _, a in seq if role == "N"}
    s_calls = [x for x in seq if x[0] == "S"]
    n_writes = [x for x in seq if x[0] == "N" and x[1] == "w"]
    s_writes = [x for x in seq if x[0] == "S" and x[1] == "w"]

    def read_before_write(first: str, second: str) -> bool:
        reads = [i for i, x in enumerate(seq) if x[0] == first and x[1] == "r"]
        writes = [i for i, x in enumerate(seq) if x[0] == second and x[1] == "w"]
        return bool(reads and writes and min(reads) < max(writes))

    if s_writes and not n_writes and read_before_write("N", "S"):
        return "read_N_write_S"
    if n_writes and s_writes:
        return "write_N_and_S"
    if n_writes and read_before_write("S", "N"):
        return "read_S_write_N"
    if len(n_apps) >= 2 and not s_calls:
        return "many_N"
    one = len(n_apps | ask_apps) == 1 and not s_calls
    if one and (len(n_writes) >= 2 or len([x for x in seq if x[0] == "N"]) >= 3):
        return "one_N_deep"
    if one and ask_apps:
        return "one_N_ask"
    if one:
        return "one_N_simple"
    return "other"


def measure_session_kinds(S: Scan, cat: dict) -> dict:
    sessions = S.sessions()
    counts = Counter(session_kind(rows, cat) for rows in sessions.values())
    n = len(sessions)
    authored = any(r.call and not is_train(r.call[0], cat) and r.call[0] != ASK_TOOL for r in S.rows if r.kind == "call")
    return {"n": n, "authored": authored, "shares": {k: pct(counts[k], n) for k, _, _ in SESSION_KINDS}}


class Table:
    def __init__(self, batch: int):
        self.batch = batch
        self.lines: list[dict] = []

    def head(self, title: str) -> None:
        self.lines.append({"head": title})

    def add(self, mid: str, label: str, value, ref, rule_id: str | None = None, fmt: str = "%", note: str = "") -> None:
        rule = THRESHOLDS.get(rule_id) if rule_id else None
        verdict = "-"
        if rule_id and rule is not None:
            if self.batch == 1 and rule_id in BATCH2_ONLY:
                verdict = "not applied (old declaration form)"
            elif value is None:
                verdict = "n/a"
            else:
                verdict = "PASS" if passes(rule, value) else "FAIL"
        self.lines.append({"id": mid, "label": label, "value": value, "reference": ref, "fmt": fmt,
                           "threshold": describe(rule) if rule else "", "verdict": verdict, "note": note})

    def failed(self) -> list[dict]:
        return [x for x in self.lines if x.get("verdict") == "FAIL"]


def passes(rule: tuple, value: float) -> bool:
    kind = rule[0]
    if kind == "range":
        return rule[1] <= value <= rule[2]
    if kind == "max":
        return value <= rule[1]
    if kind == "min":
        return value >= rule[1] - 1e-9
    return abs(value - rule[1]) <= rule[2]


def describe(rule: tuple) -> str:
    kind = rule[0]
    if kind == "range":
        return f"{rule[1]:g} - {rule[2]:g}"
    if kind == "max":
        return f"<= {rule[1]:g}"
    if kind == "min":
        return f">= {rule[1]:g}"
    return f"{rule[1]:g} +- {rule[2]:g}"


def show(value, fmt: str) -> str:
    if value is None:
        return "-"
    if isinstance(value, str):
        return value
    if fmt == "%":
        return f"{value:.1f}%"
    if fmt == "int":
        return f"{int(value):,}"
    return f"{value:.1f}"


def _dig(tree, path):
    for p in path:
        if tree is None:
            return None
        tree = tree.get(p) if isinstance(tree, dict) else None
    return tree


def render(T: Table, E_name: str, R_name: str | None) -> str:
    out = []
    width = max([len(x.get("label", "")) for x in T.lines] + [40]) + 1
    out.append(f"{'measure':<{width}} {'export':>16} {'reference':>16}  {'threshold':<11} verdict")
    for x in T.lines:
        if "head" in x:
            out.append("")
            out.append(x["head"])
            continue
        if "text" in x:
            out.append(x["text"])
            continue
        note = f"  ({x['note']})" if x["note"] else ""
        out.append(f"{x['label']:<{width}} {show(x['value'], x['fmt']):>16} {show(x['reference'], x['fmt']):>16}  "
                   f"{x['threshold']:<11} {x['verdict']}{note}")
    return "\n".join(out)


def load_catalog(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    tools = {t["name"]: t for a in doc["apps"] for t in a["tools"]}
    return {"tools": tools, "apps": {a["id"] for a in doc["apps"]}}


if __name__ == "__main__":
    sys.exit(main())
