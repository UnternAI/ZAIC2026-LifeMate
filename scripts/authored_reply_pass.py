from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


END = "<|im_end|>"


PLAN_SLOT_LIMIT = 40


def settings_lines(text: str) -> tuple[dict[str, str], list[str]]:

    headers, pairs = {}, []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key or " " in key:
            continue
        if key in HEADER_KEYS:
            headers[key] = value.strip()
        else:
            pairs.append(f"{key}={value}")
    return headers, pairs


def run_settings(runs: list[Path], settings_file: Path | None = None) -> tuple[dict[str, str], list[str]]:

    if settings_file is not None:
        return settings_lines(Path(settings_file).read_text(encoding="utf-8"))
    seen = []
    for run in runs:
        path = run / "launch_settings.txt"
        if not path.is_file():
            raise ValueError(f"{run}: no launch_settings.txt")
        seen.append((run, *settings_lines(path.read_text(encoding="utf-8"))))
    _, headers, pairs = seen[0]
    for run, other_headers, other in seen[1:]:
        if other_headers.get("code") != headers.get("code"):
            raise ValueError(f"{run.name}: code={other_headers.get('code')} differs from {seen[0][0].name} code={headers.get('code')}")
        if sorted(other) != sorted(pairs):
            diff = sorted(set(other) ^ set(pairs))
            raise ValueError(f"{run.name}: settings differ from {seen[0][0].name}: {diff}")
    return headers, pairs


def config_pairs(pairs: list[str], out: Path, sets: list[str] | None = None, pack: str | None = None) -> list[str]:

    named = any(p.startswith("c2_authored_pack=") for p in [*pairs, *(sets or [])])
    extra = [f"c2_authored_pack={pack}"] if pack and not named else []

    return [*pairs, *extra, f"run.name={json.dumps(Path(out).name)}", *(sets or [])]


def overrides(pairs: list[str]) -> dict:

    import yaml

    out: dict = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise ValueError(f"setting {pair!r} is not key=value")
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"setting {pair!r} goes below a value")
        node[parts[-1]] = yaml.safe_load(value)
    return out


def engine_tree() -> Path:

    import modules.datagen

    return Path(modules.datagen.__file__).resolve().parents[2]


def engine_commit(tree: Path) -> str:
    return subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def load_cfg(args) -> tuple[object, list[str], str]:

    from modules.datagen.runtime.configuration import load_config

    runs = [Path(r).resolve() for r in args.runs]
    headers, pairs = run_settings(runs, Path(args.settings) if args.settings else None)
    tree = engine_tree()
    commit = engine_commit(tree)
    code = headers.get("code")
    if code != commit and not args.allow_code_mismatch:
        raise SystemExit(f"refusing: the runs were solved with code={code}, the engine at {tree} is {commit} (--allow-code-mismatch)")
    used = config_pairs(pairs, Path(args.out), args.set, headers.get("pack"))
    cfg = load_config(tree / RECIPE, overrides=overrides(used))
    return cfg, used, commit


def step_kind(messages: list[dict]) -> str:

    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    return "stop" if any(m.get("role") == "tool" for m in messages[last_user + 1 :]) else "no_call"


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def collect_run(run_path: Path, admit: str) -> tuple[list[dict], Counter]:

    from modules.datagen.pipelines.native.ladder import load_rollout
    from modules.datagen.runtime.paths import run_layout
    from modules.datagen.runtime.storage.episode_store.blobs import BlobStore
    from modules.datagen.sft.episodes import load_accepted
    from modules.datagen.sft.episodes import sql

    rd = run_layout(Path(run_path).resolve())
    acc = load_accepted(rd, admit=admit)
    accepted = {a for pid, p in acc.slots.items() if acc.keeps(pid) for a in p["fields"].get("accepted_attempts", ())}
    blobs = BlobStore(rd.blobs)
    found = {}
    for attempt_id, track, sha in sql(rd.ledger, "SELECT attempt_id, track, rollout_sha FROM attempts"):
        if attempt_id in accepted:
            ro = load_rollout(blobs, sha)
            found[(ro.case_id, track)] = (attempt_id, track, ro)
    prompts = row_prompts(rd.rows)
    items, skipped = [], Counter()
    for key in sorted(found):
        attempt_id, track, ro = found[key]
        item, why = item_of(rd.root.name, attempt_id, track, ro, prompts)
        if item is None:
            skipped[why] += 1
        else:
            items.append(item)
    return items, skipped


def allowed_rows(paths: list[str]) -> set[str]:

    missing = [str(p) for p in paths if not Path(p).is_file()]
    if missing:
        raise SystemExit(f"--only-rows: no such file {missing} (paths are read from the engine tree's folder: give absolute paths)")
    return {str(row.get("key") or row["id"]) for path in paths for row in read_jsonl(Path(path))}


def public(item: dict) -> dict:
    return {k: item[k] for k in FIELDS}


@dataclass(frozen=True)
class ReplySlot:


    plan_id: str
    seed: int = 0
    case: str = "reply"
    cell_key: None = None
    source_ref: str = ""
    tracks: tuple[str, ...] = ("asr",)
    priority: int = 0


def slot_of(item: dict) -> ReplySlot:
    return ReplySlot(item["plan_id"], source_ref=f"reply:{item['row_id']}", tracks=(item["track"],))


def make_backend(provider, effort, max_tokens, tok, ledger, item, system_rules):

    from modules.datagen.pipelines.native.ladder import budget_key
    from modules.datagen.runtime.episode.backends import TeacherBackend

    return TeacherBackend(
        provider, effort, max_tokens, "native", "asr_aod2", tok, ledger, item["plan_id"],
        case=budget_key("c2", item["track"], "solver"), before_send=None, system_rules=system_rules,
    )


class _Built(Exception):


    def __init__(self, request):
        super().__init__("built")
        self.request = request


async def built_request(backend, capture, prior):


    async def stop(request):
        raise _Built(request)

    backend._send = stop
    try:
        await backend.decide(capture, prior, resample=0)
    except _Built as b:
        return b.request
    raise RuntimeError("decide() returned without building a request")


def request_sha256(messages, tools) -> str:
    blob = json.dumps({"messages": list(messages), "tools": list(tools)}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def draw_record(k: int, decision=None, reply: str | None = None, verdict: dict | None = None, error: str | None = None) -> dict:

    verdict = verdict or {}
    usage = getattr(decision, "usage", None)
    call = getattr(decision, "call", None)
    return {
        "k": k,
        "reply": reply,
        "reasons": list(verdict.get("reasons") or []),
        "flags": list(verdict.get("flags") or []),
        "unseen_numbers": list(verdict.get("unseen_numbers") or []),
        "unseen_codes": list(verdict.get("unseen_codes") or []),
        "unseen_names": list(verdict.get("unseen_names") or []),
        "tool_call": call["name"] if call else None,
        "finish_reason": getattr(decision, "finish_reason", None),
        "request_sha256": getattr(decision, "request_sha256", None),
        "served_model": getattr(decision, "served_model", None),
        "usage": {"prompt_tokens": usage.input_tokens, "completion_tokens": usage.output_tokens} if usage else None,
        "error": error,
    }


def settle(rec: dict, dispatched: bool) -> dict:

    if rec["status"] not in ("pass", "unsent") and not dispatched:
        return {**rec, "status": "unsent", "disposition": ["unsent", None, ["not_dispatched"]]}
    if rec["status"] == "unsent" and dispatched:
        return {**rec, "status": "error", "disposition": ["blocked_infra", None, ["dispatched_unrecorded"]]}
    return rec


async def run_items(items: list[dict], solve, concurrency: int, state: dict, finish) -> list:

    sem = asyncio.Semaphore(concurrency)

    async def one(item):
        async with sem:
            try:
                rec = unsent_record(item) if state.get("stop") else await solve(item)
            except Exception as e:
                rec = failed_record(item, e)
            finish(item, rec)

    got = await asyncio.gather(*(one(i) for i in items), return_exceptions=True)
    for item, res in zip(items, got):
        if isinstance(res, BaseException):
            print(f"unrecorded {item['row_id']}: {type(res).__name__}: {res}"[:500], flush=True)
    return got


def _pct(values: list[int], q: float):
    return values[round(q * (len(values) - 1))] if values else None


def summary(records: list[dict]) -> dict:

    draws = [d for r in records for d in r["draws"]]
    kept = [r["reply"] for r in records if r["status"] == "pass"]
    lengths = sorted(len(x) for x in kept)
    counts = Counter(kept)
    usage = [d["usage"] for d in draws if d.get("usage")]
    return {
        "items": len(records),
        "by_status": dict(Counter(r["status"] for r in records)),
        "by_kind": dict(Counter(r["kind"] for r in records)),
        "pass_by_kind": dict(Counter(r["kind"] for r in records if r["status"] == "pass")),
        "reasons": dict(Counter(x for d in draws for x in d["reasons"]).most_common()),
        "errors": dict(Counter((d["error"] or "").split(": ", 1)[0] for d in draws if d.get("error"))),
        "draws_used": len(draws),
        "first_draw_pass_share": round(sum(r["status"] == "pass" and len(r["draws"]) == 1 for r in records) / len(records), 4) if records else None,
        "reply_chars": {"p10": _pct(lengths, 0.1), "p50": _pct(lengths, 0.5), "p90": _pct(lengths, 0.9)},
        "distinct_replies": len(counts),
        "top_reply_share": round(counts.most_common(1)[0][1] / len(kept), 4) if kept else None,
        "replies_with_digit": sum(any(c.isdigit() for c in x) for x in kept),
        "tokens": {"prompt": sum(u["prompt_tokens"] for u in usage), "completion": sum(u["completion_tokens"] for u in usage)},
    }


def replies_text(records: list[dict]) -> str:

    out = []
    for r in records:
        out.append(f"== {r['run']} | {r['case_id']}.{r['track']} s{r['step_index']} | {r['kind']} | {r['status']}")
        out.append(f"   old : {r['old_reply']}")
        out.append(f"   kept: {r['reply']}")
        for d in r["draws"]:
            if d.get("error"):
                out.append(f"   draw {d['k']} error: {d['error']}")
            elif d["reasons"]:
                out.append(f"   draw {d['k']} refused {d['reasons']}: {d['reply'] if d['reply'] is not None else '(call ' + str(d['tool_call']) + ')'}")
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--runs", nargs="+", required=True)
    r.add_argument("--env-file", required=True)
    r.add_argument("--settings")
    r.add_argument("--set", action="append", default=[])
    r.add_argument("--draws", type=int, default=3)
    r.add_argument("--limit", type=int)
    r.add_argument("--skip", type=int, default=0, help="start at this item (a plan holds at most 40 slots)")
    r.add_argument("--only-rows", nargs="+", help="exported row files (rows/sft.jsonl): only items whose row is in them")
    r.add_argument("--concurrency", type=int)
    r.add_argument("--effort", default="low")
    r.add_argument("--admit", choices=("ledger", "candidate"), default="candidate",
                   help="native runs park verified slots as candidates (blocked_infra + candidate_requires_release_evidence)")
    r.add_argument("--allow-code-mismatch", action="store_true")
    r.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "report":
        return report(args)
    if args.draws < 1:
        raise SystemExit("--draws must be at least 1")
    return dry_run(args) if args.dry_run else real_run(args)


if __name__ == "__main__":
    sys.exit(main())
