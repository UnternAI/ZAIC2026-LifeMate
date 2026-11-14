from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

import authored_regrade_rc2 as rg
import authored_think_chunks as chunks
import authored_think_pass as tp
from authored_action_only_rows import MASK_CLOSE, OPEN, dumps_like, split_row

rp = tp.rp
LANE = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent

REPLY_KINDS = rg.REPLY_KINDS

CALL_REASONS = frozenset({"tool_name_mismatch", "arguments_mismatch", "multi_call", "bad_arguments"})

DONE = ("pass", "no_reply")

RESUMABLE = frozenset({"not_dispatched", "run_stopped", "budget_exhausted", "item_error:RateLimited"})
RATE_STATUS = frozenset({429})
RATE_STRIDE = 1000
RATE_CAP_S = 240.0
PER_PROCESS = 4


def row_key(row: dict) -> str:
    return str(row.get("key") or row["id"])


def is_masked(row: dict) -> bool:

    s = row.get("segments") or []
    return (len(s) == 3 and [bool(f) for _, f in s] == [False, False, True] and s[0][0].endswith(OPEN)
            and s[1][0] == MASK_CLOSE and s[2][0].startswith("\n\n"))


def trained_tail(row: dict) -> str | None:

    s = row["segments"]
    if is_masked(row):
        return s[1][0] + s[2][0]
    if len(s) == 2 and not s[0][1] and s[1][1] and s[1][0].count(rg.REPLY_MARK) == 1:
        return rg.REPLY_MARK + s[1][0].partition(rg.REPLY_MARK)[2]
    return None


def action_of(row: dict) -> str:
    tail = trained_tail(row)
    if tail is None:
        raise LabelError(f"{row_key(row)}: row form not recognised")
    return tail[len(rg.REPLY_MARK):]


def need_of(row: dict, meta: dict) -> str | None:

    native = meta.get("thinking_source") == "teacher_native"
    if is_masked(row):
        return "native_masked" if native else "masked_in_export"
    return None if native else "solver_note"


def pin_of(run: Path) -> str:

    path = run / "launch_settings.txt"
    headers = rp.settings_lines(path.read_text(encoding="utf-8"))[0] if path.is_file() else {}
    return (headers.get("code") or "unknown")[:7]


def run_of(key: str) -> str:
    parts = key.split(":")
    if len(parts) != 5 or parts[0] != "datagen":
        raise SystemExit(f"row key {key!r} is not datagen:<run>:<case>:<track>:s<step>")
    return parts[1]


class RateLimited(Exception):
    ...


class ReplayMissing(Exception):
    ...


class ReplayMismatch(Exception):
    ...


class Cooldown:


    def __init__(self, sleep: Callable | None = asyncio.sleep, clock: Callable = time.monotonic):
        self.sleep, self.clock, self.until = sleep, clock, 0.0

    async def wait(self) -> None:
        while self.sleep is not None and (left := self.until - self.clock()) > 0:
            await self.sleep(left)

    def hold(self, seconds: float) -> None:
        if self.sleep is not None:
            self.until = max(self.until, self.clock() + seconds)


class EventLog:


    def __init__(self, path: Path):
        self.path = path

    def write(self, event: dict) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")


class Drawer:


    def __init__(self, backend: Any, item: dict, offset: int, cool: Cooldown, log: EventLog | None,
                 retries: int, base_s: float):
        self.backend, self.item, self.offset, self.cool, self.log = backend, item, offset, cool, log
        self.retries, self.base_s = retries, base_s

    async def decide(self, capture: Any, prior: Any, *, resample: int) -> Any:
        from modules.datagen.runtime.providers.base import ProviderError

        n = 0
        while True:
            await self.cool.wait()
            index = self.offset + resample + RATE_STRIDE * n
            try:
                return await self.backend.decide(capture, prior, resample=index)
            except ProviderError as e:
                if e.status not in RATE_STATUS:
                    raise
                n += 1
                delay = min(RATE_CAP_S, self.base_s * 2 ** (n - 1))
                if self.log is not None:
                    self.log.write({"row_id": self.item["row_id"], "plan_id": self.item["plan_id"],
                                    "draw": self.offset + resample, "resample": index, "status": e.status,
                                    "retry": n, "wait_s": delay, "at": time.time()})
                if n > self.retries:
                    raise RateLimited(f"HTTP {e.status} on {n} sends of draw {self.offset + resample}") from e
                self.cool.hold(delay)


def controllers_of(path: Path) -> list[Path]:

    path = path.resolve()
    if (path / "controller").is_dir():
        return [path / "controller"]
    found = [c / "controller" for c in sorted(path.glob("chunk_*")) if (c / "controller").is_dir()]
    if not found:
        raise SystemExit(f"--replay {path}: no controller/ journal in it or in its chunk_* folders")
    return found


class Journal:


    def __init__(self, paths: list[Path]):
        self.calls: dict[str, tuple[Path, dict]] = {}
        for path in paths:
            for controller in controllers_of(path):
                for rec in journal_calls(controller):
                    key = rec["dispatch"]["logical_key"]
                    if key in self.calls and self.calls[key][1] != rec:
                        raise SystemExit(f"--replay: two different records for {key}")
                    self.calls[key] = (controller, rec)
        if not self.calls:
            raise SystemExit("--replay: no recorded draw in the given journals")
        self.slots = {key.rsplit("/", 2)[0] for key in self.calls}

    def dispatched(self, plan_id: str) -> bool:
        return plan_id in self.slots


    def sender(self, profile: Any, parser: Any) -> Callable:

        from modules.datagen.contracts.core import canonical_bytes
        from modules.datagen.runtime.accounting import native_response_object
        from modules.datagen.runtime.profiles import Adapter
        from modules.datagen.runtime.providers.base import ProviderError, flatten_body

        if profile.adapter != "qwencloud":
            raise SystemExit(f"--replay knows the qwencloud stream only, not adapter {profile.adapter!r}")
        stream = SimpleNamespace(adapter=Adapter.QWENCLOUD_CHAT)


        return send


def hidden_words_grade(args: argparse.Namespace) -> Callable:

    from modules.datagen.checks.episode import rc2
    from modules.datagen.runtime.paths import run_layout
    from modules.datagen.runtime.storage.episode_store.blobs import BlobStore
    from modules.datagen.sft.episodes import load_accepted
    from modules.datagen.sources.base import load_case

    def grade_for(items: list[dict]) -> Callable:
        paths = {Path(r).resolve().name: Path(r).resolve() for r in args.runs}
        cases: dict[tuple[str, str], Any] = {}
        for name in sorted({i["run"] for i in items}):
            rd = run_layout(paths[name])
            acc, blobs = load_accepted(rd, admit=args.admit), BlobStore(rd.blobs)
            for slot in acc.slots.values():
                for case_id, sha in (slot["fields"].get("case_blobs") or {}).items():
                    cases[(name, case_id)] = (blobs, sha)
        words = {}
        for item in items:
            blobs, sha = cases[(item["run"], item["case_id"])]
            words[id(item["capture"])] = tuple(rc2.hidden_words(load_case(blobs, sha), item["capture"], item["track"]))

        def grade(capture: Any, decision: Any) -> Any:
            return rc2.grade(capture, decision, hidden_words=words[id(capture)])

        return grade

    return grade_for


def pending(items: list[dict], records: dict[str, list[dict]], draws: int,
            retry_blocked: bool) -> tuple[list[dict], dict[str, list[int]], Counter]:

    todo, offsets, states = [], {}, Counter()
    for item in items:
        recs = records.get(item["row_id"], [])
        last = recs[-1] if recs else None
        recorded = 1 + max((d["k"] for r in recs for d in r["draws"]), default=-1)
        judged = sum(1 for r in recs for d in r["draws"] if not d.get("error"))
        if last is None:
            state = "new"
        elif last["status"] in DONE:
            state = last["status"]
        elif judged >= draws:
            state = "exhausted"
        elif set(last["disposition"][2]) <= RESUMABLE or last["status"] == "unsent":
            state = "resume"
        else:
            state = "retry_blocked" if retry_blocked else "blocked"
        states[state] += 1
        if state in ("new", "resume", "retry_blocked"):
            todo.append(item)
            if recorded:
                offsets[item["row_id"]] = [recorded, judged]
    return todo, offsets, states


def layout(width: int, n_chunks: int) -> tuple[int, int]:

    processes = max(1, min(n_chunks, math.ceil(width / PER_PROCESS)))
    return processes, max(1, math.ceil(width / processes))


def combined(recs: list[dict]) -> dict:

    last = recs[-1]
    if len(recs) == 1:
        return last
    draws = sorted((d for r in recs for d in r["draws"]), key=lambda d: d["k"])
    return tp.complete_record({**last, "draws": draws})


def plan_options(args: argparse.Namespace) -> list[str]:

    opts = chunks.pass_options(args, selection=True)
    return opts[2:]


class LabelError(ValueError):
    ...


def read_records(paths: list[Path]) -> dict[str, list[dict]]:

    out: dict[str, list[dict]] = {}
    for path in paths:
        if not Path(path).is_file():
            raise SystemExit(f"--thinking: no such file {path}")
        for rec in rp.read_jsonl(Path(path)):
            if rec.get("row_id"):
                out.setdefault(str(rec["row_id"]), []).append(rec)
    return out


def reproduces(draw: dict) -> bool:

    return not draw.get("error") and not any(r in CALL_REASONS or r.startswith(CALL_PREFIXES) for r in draw["reasons"])


def disputed(recs: list[dict]) -> bool:

    judged = [d for r in recs for d in r["draws"] if not d.get("error")]
    return bool(recs) and recs[-1]["status"] == "no_reply" and bool(judged) and not any(map(reproduces, judged))


def reply_text(action: str) -> str:
    return action[:action.rfind(rg.REPLY_END)] if rg.REPLY_END in action else action


def check_labels(row_in: dict, row_replied: dict, row_out: dict, fields: dict, rec: dict | None) -> None:

    key = row_key(row_in)
    for name in ("key", "id", "source", "behaviour"):
        if row_out.get(name) != row_in.get(name):
            raise LabelError(f"{key}: {name} changed")
    if row_out["segments"][0] != row_in["segments"][0]:
        raise LabelError(f"{key}: prompt changed")
    before, after = action_of(row_in), action_of(row_out)
    if row_in["behaviour"] in REPLY_KINDS:
        if after != before:
            end = before[before.rfind(rg.REPLY_END):] if rg.REPLY_END in before else ""
            allowed = ((fields.get("reply_source") == TEACHER_PASS and rec is not None
                        and after == rec["reply"].strip() + end)
                       or (fields.get("reply_source") == "teacher_reply_pass" and after == action_of(row_replied)))
            if not allowed:
                raise LabelError(f"{key}: reply changed without a draw or reply record that supplies it")
    elif after != before:
        raise LabelError(f"{key}: call changed")
    source = fields["thinking_source"]
    if source == TEACHER_PASS and row_out["segments"][-1][0] != rec["thinking"] + rg.REPLY_MARK + after:
        raise LabelError(f"{key}: thinking is not the draw's text verbatim")
    if source == NATIVE_SOLVE and row_out != row_in:
        raise LabelError(f"{key}: a native row changed")
    if source == MASKED and not is_masked(row_out):
        raise LabelError(f"{key}: a masked row is not in the masked form")


def draw_meta(rec: dict) -> dict:
    won = rec["draws"][-1]
    return {"k": won["k"], "draws_used": len(rec["draws"]), "request_sha256": won.get("request_sha256"),
            "served_model": won.get("served_model")}


def full_group(export: Path, rows: list[dict], given: str | None) -> str | None:
    if given:
        return given
    manifest = export / "manifest.json"
    group = (json.loads(manifest.read_text(encoding="utf-8")).get("rows") or {}).get("group") if manifest.is_file() else None
    if group:
        return group
    groups = {r["group"] for r in rows if not is_masked(r)}
    return next(iter(groups)) if len(groups) == 1 else None


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("steps")
    s.add_argument("--export", required=True, type=Path)
    s.add_argument("--runs-root", required=True, nargs="+", type=Path)
    s.add_argument("--out", required=True, type=Path)
    r = sub.add_parser("run")
    r.add_argument("--base", required=True, type=Path)
    r.add_argument("--pin", required=True)
    r.add_argument("--tree", type=Path)
    r.add_argument("--steps", type=Path)
    r.add_argument("--runs-file", type=Path)
    r.add_argument("--width", type=int, default=16)
    r.add_argument("--retry-blocked", action="store_true")
    pass_parser(r)
    c = sub.add_parser("chunk")
    c.add_argument("--out", required=True)
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--offsets", type=Path)
    pass_parser(c)
    f = sub.add_parser("fold")
    f.add_argument("--export", required=True, type=Path)
    f.add_argument("--thinking", required=True, nargs="+", type=Path)
    f.add_argument("--out", required=True, type=Path)
    f.add_argument("--replies", nargs="+", type=Path)
    f.add_argument("--group")
    f.add_argument("--deliver-disputed", action="store_true")
    f.add_argument("--terminal-reply", choices=("draw", "label"), default="draw")
    args = ap.parse_args(argv)
    return {"steps": cmd_steps, "run": cmd_run, "chunk": cmd_chunk, "fold": cmd_fold}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
