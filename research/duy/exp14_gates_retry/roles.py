from __future__ import annotations

import json
import re


def call_key(name: str, args) -> str:
    return name + json.dumps(args, sort_keys=True, ensure_ascii=False)


def ok(result) -> bool:
    return not (isinstance(result, dict) and result.get("ok") is False)


def g3_issue(name: str, args, schema: dict, done_writes: set) -> str | None:

    if schema.get("kind") != "write" or call_key(name, args) not in done_writes:
        return None
    return G3_MSG.format(tool=name)


def _lists(obj) -> list:
    return [v for v in obj.values() if isinstance(v, list)] if isinstance(obj, dict) else []


def empty_lookup(result) -> bool:
    ls = _lists(result)
    return ok(result) and bool(ls) and all(len(v) == 0 for v in ls)


def retry_args(args, schema: dict) -> dict | None:

    if not isinstance(args, dict):
        return None
    props = (schema.get("parameters") or {}).get("properties") or {}
    req = set((schema.get("parameters") or {}).get("required") or [])
    for k in QUERY_KEYS:
        v = args.get(k)
        if isinstance(v, str) and k in props:
            short = KIN.sub("", v.strip()).strip()
            if short and short != v.strip():
                return {**args, k: short}


    def free_text(k, v):
        p = props.get(k) or {}
        return (isinstance(v, str) and p.get("type") == "string" and "enum" not in p and "x-ref" not in p
                and not re.match(r"^\d{4}-\d{2}-\d{2}", v) and not re.match(r"^\d{1,2}:\d{2}", v))
    drop = [k for k, v in args.items() if k not in req and free_text(k, v)]
    if drop:
        return {k: v for k, v in args.items() if k not in drop}
    return None


def r1_merge(first: dict, rargs: dict, second) -> dict:
    return {**first, "retry": {"arguments": rargs, "result": second}}
