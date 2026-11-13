from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

RECIPE = "configs/datagen/recipes/syn_authored_qwen4.yaml"
SLOT = re.compile(r"(w[01]\.b\d)")

NEEDS_APPS = frozenset(
    {
        "uncaused_read",
        "slot_reads_before_write",
        "bridge_undeclared",
        "bridge_missing",
        "xref_not_visible",
        "result_path_missing",
        "call_invalid",
        "provenance_missing",
        "effect_missing",
        "effect_unclaimed",
        "effect_id_ref",
        "skeleton_mismatch",
    }
)
APPS_SCOPE = (
    "apps/<role>.json: add a tool, a parameter, a filter or a result field (never rename or remove an existing name)",
    "links.json: add edges for the values that now cross",
    "worlds/w0.json, worlds/w1.json: add rows or fields (existing ids and values stay)",
)
RETEST = "the offline check of the whole pack (every earlier stage and every slot must stay clean)"


def slot_of(issue: dict) -> str | None:
    m = SLOT.search(str(issue.get("where") or issue.get("path") or ""))
    return m.group(1) if m else None


def scope_of(stage: str, code: str, slot: str | None) -> list[str]:
    name = slot or "<slot>"
    if stage == "apps":
        return list(APPS_SCOPE)
    if stage == "flows":
        own = [f"flows/{name}.json"]
        return own + list(APPS_SCOPE) if code.split(":")[0] in NEEDS_APPS else own
    if stage == "scenarios":
        return [
            f"scenarios/{name}.json",
            f"flows/{name}.json: literal values and must_say (the flow id, the cell shape and the phenomena stay)",
            "worlds/w0.json, worlds/w1.json: the rows that collide with the reference (existing ids stay)",
        ]
    if stage == "asr":
        return [f"asr/{name}.json"]
    return [f"{stage}/{name}.json"]


def tickets(report: dict, flows: dict[str, str], notes: str | None) -> list[dict]:
    out = []
    for issue in report.get("issues", ()):
        stage, code = str(issue.get("stage") or report.get("stage") or ""), str(issue.get("code") or "")
        slot = slot_of(issue)
        out.append(
            {
                "slot": slot,
                "flow": flows.get(slot or ""),
                "stage": stage,
                "gate": "offline_check",
                "reason": code,
                "evidence": f"{issue.get('where') or ''}: {issue.get('message') or ''}".strip(": "),
                "scope": scope_of(stage, code, slot),
                "retest": RETEST,
            }
        )
    if out and notes:
        out[0] = {**out[0], "station_diagnosis": notes}
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("family")
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--notes", type=Path, help="the diagnosis of the station that stopped (kept with the tickets)")
    ap.add_argument("--no-check", action="store_true")
    args = ap.parse_args(argv[1:])
    root = args.root.resolve()
    pack = root / "packs" / args.family / f"v{args.version}"
    check = root / "check" / args.family
    if not pack.is_dir():
        print(f"no pack at {pack}", file=sys.stderr)
        return 2
    if not args.no_check:
        subprocess.run(
            [sys.executable, "-m", "modules.datagen", "plan", "--recipe", RECIPE, "--set", f"c2_authored_pack={pack}", "--out", str(check)],
            env={**os.environ},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    report_path = check / "report.json"
    if not report_path.is_file():
        print(f"no check report at {report_path}", file=sys.stderr)
        return 2
    report = json.loads(report_path.read_text(encoding="utf-8"))
    flows = {}
    for path in sorted((pack / "flows").glob("w*.json")) if (pack / "flows").is_dir() else ():
        try:
            flows[path.stem] = json.loads(path.read_text(encoding="utf-8")).get("flow")
        except ValueError:
            continue
    notes = args.notes.read_text(encoding="utf-8") if args.notes and args.notes.is_file() else None
    found = tickets(report, flows, notes)
    out = root / "feedback" / args.family / "stage_tickets.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(found, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"family": args.family, "stage": report.get("stage"), "ok": report.get("ok"), "tickets": len(found), "file": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
