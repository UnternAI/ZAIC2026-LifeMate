from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

CLOSE = "</think>"
SUFFIX = "_action_only"
SUFFIX_REPLY = "_response_only"
OPEN = "<think>\n"
MASK_CLOSE = "\n</think>"


class RowError(ValueError):
    pass


def dumps_like(line: str, row: dict):

    for kw in (
        {"ensure_ascii": False},
        {"ensure_ascii": False, "separators": (",", ":")},
        {"ensure_ascii": True},
        {"ensure_ascii": True, "separators": (",", ":")},
    ):
        if json.dumps(row, **kw) == line:
            return lambda obj, kw=kw: json.dumps(obj, **kw)
    raise RowError("the row does not round-trip through json with a known setting")


def split_row(row: dict, group: str | None, form: str = "masked") -> dict:
    segments = row.get("segments")
    if not isinstance(segments, list) or not segments:
        raise RowError("no segments")
    flags = [bool(flag) for _, flag in segments]
    if sum(flags) != 1:
        raise RowError(f"{sum(flags)} trained segments, want exactly 1")
    if not flags[-1]:
        raise RowError("the trained segment is not the last one")
    target = segments[-1][0]
    if target.count(CLOSE) != 1:
        raise RowError(f'{target.count(CLOSE)} "{CLOSE}" in the trained text, want exactly 1')
    cut = target.index(CLOSE) + len(CLOSE)
    while cut < len(target) and target[cut] == "\n":
        cut += 1
    thinking, action = target[:cut], target[cut:]
    if not action.strip():
        raise RowError("nothing after the thinking")
    base = row.get("group") or group
    if not base:
        raise RowError("the row has no group and --group was not given")
    if base.endswith((SUFFIX, SUFFIX_REPLY)):
        raise RowError(f"group {base!r} is already a masked group")
    flag_on, flag_off = segments[-1][1], type(segments[-1][1])(0)
    out = dict(row)
    if form == "context":
        out["segments"] = [*segments[:-1], [thinking, flag_off], [action, flag_on]]
        out["group"] = base + SUFFIX
        if "".join(t for t, _ in out["segments"]) != "".join(t for t, _ in segments):
            raise RowError("the joined text changed")
    else:
        if not segments[-2][0].endswith(OPEN) if len(segments) > 1 else True:
            raise RowError("the prompt does not end with the open thinking tag")
        if not target[target.index(CLOSE) + len(CLOSE):].startswith("\n\n") or action.startswith("\n"):
            raise RowError("the action does not follow the closing tag after exactly one blank line")
        out["segments"] = [*segments[:-1], [MASK_CLOSE, flag_off], ["\n\n" + action, flag_on]]
        is_reply = str(row.get("behaviour")) in ("stop", "no_call")
        if is_reply == action.lstrip().startswith("<tool_call>"):
            raise RowError(f"behaviour {row.get('behaviour')!r} does not fit the action")
        out["group"] = "response_only" if is_reply else "action_only"
        if out["segments"][:-2] != segments[:-1] or out["segments"][-1][0][2:] != target[target.index(CLOSE) + len(CLOSE) + 2:]:
            raise RowError("the prompt or the action changed")
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--form", choices=("masked", "context"), default="masked")
    ap.add_argument("--group", help="group of rows that carry none (the output group is this plus _action_only)")
    ap.add_argument("--only-keys", type=Path, help="a file of row keys, one per line: write only those rows")
    args = ap.parse_args(argv[1:])
    only = None
    if args.only_keys:
        only = {x.strip() for x in args.only_keys.read_text(encoding="utf-8").splitlines() if x.strip()}
    if args.out.resolve() == args.rows.resolve():
        print("refusing to overwrite the input", file=sys.stderr)
        return 2
    lines, errors = [], []
    groups, behaviour = Counter(), Counter()
    thinking_chars = action_chars = 0
    for n, line in enumerate(args.rows.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = None
        try:
            row = json.loads(line)
            if only is not None and (row.get("key") or row.get("id")) not in only:
                continue
            dump = dumps_like(line, row)
            out = split_row(row, args.group, args.form)
        except (RowError, json.JSONDecodeError) as exc:
            errors.append(f"line {n} ({(row.get('key') or row.get('id')) if isinstance(row, dict) else '?'}): {exc}")
            continue
        lines.append(dump(out))
        groups[out["group"]] += 1
        behaviour[str(out.get("behaviour"))] += 1
        thinking_chars += len(row["segments"][-1][0]) - len(out["segments"][-1][0])
        action_chars += len(out["segments"][-1][0])
    if errors:
        print(json.dumps({"rows_read": len(lines) + len(errors), "errors": len(errors), "first": errors[:10]}, ensure_ascii=False, indent=1), file=sys.stderr)
        return 2
    if not lines and only is None:
        print("no rows", file=sys.stderr)
        return 2
    args.out.write_text("".join(x + "\n" for x in lines), encoding="utf-8")
    print(json.dumps({"form": args.form, "rows": len(lines), "out": str(args.out), "by_group": dict(groups), "by_behaviour": dict(behaviour),
                      "chars_moved_out_of_loss": thinking_chars, "chars_with_loss": action_chars}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
