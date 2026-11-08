from __future__ import annotations

import json
import re
from datetime import datetime, timedelta

KEEP_NAMES = frozenset({"name", "title", "location"})
DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?([+-]\d{2}:\d{2}|Z)?$")


def is_window_param(p: dict) -> bool:
    return (p.get("format") in ("date", "date-time", "time") or
            bool(re.search(r"YYYY-MM-DD|ISO-8601|HH:MM", p.get("description") or "")))


def _one_of(spec: dict) -> set:
    out = set()
    for grp in (spec.get("parameters") or {}).get("x-one-of") or spec.get("x-one-of") or []:
        out.update(grp if isinstance(grp, (list, tuple, set)) else [grp])
    return out


def optdrop(spec: dict, args: dict) -> tuple[dict, list[str]]:
    if spec.get("kind") != "write" or not isinstance(args, dict) or not args:
        return args, []
    params = spec.get("parameters") or {}
    props, req = params.get("properties", {}), set(params.get("required", []))
    if not any(not props.get(k, {}).get("x-ref") for k in req):
        return args, []
    one_of = _one_of(spec)
    drop = []
    for k in args:
        p = props.get(k)
        if not isinstance(p, dict) or k in req or k in one_of or p.get("x-ref") or is_window_param(p):
            continue
        if "enum" in p or (p.get("type") == "string" and p.get("x-match") == "fuzzy"
                           and k not in KEEP_NAMES and not k.endswith(KEEP_SUFFIXES)):
            drop.append(k)
    return ({k: v for k, v in args.items() if k not in drop}, drop) if drop else (args, [])


def anchors_from(results: list) -> list[datetime]:
    out = []

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        else:
            d = _dt(x)
            if d is not None:
                out.append(d)
    for r in results:
        walk(r)
    return out


def _local(d: datetime) -> datetime:

    return d.replace(tzinfo=None)


def _same_format(d: datetime, like: str) -> str:

    tz = like[19:] if len(like) > 19 and like[16] == ":" else like[16:] if len(like) > 16 and like[16] != ":" else ""
    body = d.strftime("%Y-%m-%dT%H:%M:%S") if len(like) >= 19 and like[16] == ":" else d.strftime("%Y-%m-%dT%H:%M")
    return body + tz


def timefix(spec: dict, args: dict, utterance: str, prior_results: list) -> tuple[dict, list[dict]]:
    if spec.get("kind") != "write" or not isinstance(args, dict):
        return args, []
    offs = find_offsets(utterance or "")
    if len(offs) != 1:
        return args, []
    off = timedelta(minutes=offs[0])
    anchors = sorted({_local(a) for a in anchors_from(prior_results)})
    if not anchors:
        return args, []
    new, log = dict(args), []
    for k, v in args.items():
        d = _dt(v)
        if d is None:
            continue
        d = _local(d)
        if any(d == a + off for a in anchors):
            continue
        same = [a for a in anchors if a == d]
        flip = [a for a in anchors if a - off == d]
        base = same or flip
        if len(base) == 1:
            new[k] = _same_format(base[0] + off, v)
            log.append({"key": k, "from": v, "to": new[k], "kind": "forgot" if same else "flip", "offset_min": offs[0]})
    return (new, log) if log else (args, [])


def tool_results_from_messages(messages: list[dict]) -> list:
    out = []
    for m in messages:
        if m.get("role") == "tool":
            try:
                out.append(json.loads(m["content"]))
            except (TypeError, ValueError):
                pass
    return out
