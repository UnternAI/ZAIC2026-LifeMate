from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from authored_history_plan import row_ids, shift_steps, specs_of, tool_index

WORDS = (4, 18)
CHARS_PER_TOKEN = 3.25
EXCHANGE_OVERHEAD = 40
FREE_SHARE = 0.75


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fold(text: str) -> str:
    return unicodedata.normalize("NFC", str(text)).lower()


def says(text: str, term: str) -> bool:

    t = fold(term).strip()
    if not t:
        return False
    return re.search(rf"(?<!\w){re.escape(t)}(?!\w)", fold(text)) is not None


def exchange_kind(calls: list[dict], tools: dict[str, dict]) -> str:
    kinds = {(tools.get(c["tool"]) or {}).get("kind") for c in calls}
    if not calls:
        return "no_call"
    if kinds == {"read"}:
        return "read"
    return "write" if kinds == {"write"} else "read_write"


class Lint:

    def bad(self, slot: str, code: str, message: str) -> None:
        self.issues.append({"slot": slot, "code": code, "message": message})


    def result(self, slot, where, call, result, frozen_rows, seen_rows) -> None:
        tool = call["tool"]
        app = tool.split(".")[0]
        if not isinstance(result, dict) or result.get("ok") is False or result.get("done") is False:
            self.bad(slot, "results:failed", f"{where}: {tool} did not succeed: {json.dumps(result, ensure_ascii=False)[:160]}")
            return
        rows = row_ids(result, app)
        if (self.tools.get(tool) or {}).get("kind") != "read":
            return
        if not rows:
            self.bad(slot, "results:empty_read", f"{where}: {tool} returns no row")
        for row in sorted(set(rows) & frozen_rows):
            self.bad(slot, "results:final_row", f"{where}: {tool} returns {row}, a row the final request or the base history returns")
        for row in sorted(set(rows) & seen_rows):
            self.bad(slot, "results:row_twice", f"{where}: {tool} returns {row}, which an earlier added read already returned")
        seen_rows.update(rows)

    def text(self, slot, where, user_vi, assistant_vi, said_en, entry) -> None:
        n = len(user_vi.split())
        if not WORDS[0] <= n <= WORDS[1]:
            self.bad(slot, "texts:length", f"{where}: the user text has {n} words; keep it between {WORDS[0]} and {WORDS[1]}")
        both = f"{user_vi} {assistant_vi}"
        for term in [*(entry.get("must_say") or ()), *(entry.get("withheld") or ())]:
            if says(both, term) or says(said_en, term):
                self.bad(slot, "texts:slot_value", f"{where}: {term!r} is a value of the final request (must_say or withheld)")
        for term in entry.get("must_not_say") or ():
            if says(both, term):
                self.bad(slot, "texts:must_not_say", f"{where}: the Vietnamese texts say {term!r}, which the slot must not say")
        for name in [*self.tools, *self.specs]:
            if says(both, name):
                self.bad(slot, "texts:name", f"{where}: the Vietnamese texts name {name}")
        for row in re.findall(r"(?<!\w)[a-z]{1,12}_\d{1,4}(?!\w)", both):
            self.bad(slot, "texts:row_id", f"{where}: the Vietnamese texts hold the row id {row}")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pack", required=True, type=Path)
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--check", required=True, type=Path)
    ap.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = ap.parse_args(argv[1:])
    report = Lint(args.pack.resolve(), args.base.resolve(), _load(args.plan), args.check.resolve()).run()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=1))
    else:
        for i in report["issues"]:
            print(f"{i['slot']}  {i['code']}  {i['message']}")
        print(json.dumps({"violations": report["violations"], "reverted": report["reverted"], "stats": report["stats"]}, ensure_ascii=False))
    return 1 if report["violations"] else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
