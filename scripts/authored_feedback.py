from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.datagen.sources.authored import feedback
from modules.datagen.sources.authored.pack import AuthoredPack


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _dump(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def load_packs(paths: list[Path]) -> list[AuthoredPack]:

    packs: dict[str, tuple[int, AuthoredPack]] = {}
    for path in paths:
        pack = AuthoredPack.load(path, strict=False)
        if pack.family is None:
            raise SystemExit(f"{path}: pack without family.json")
        name = pack.root.name
        version = int(name[1:]) if name[:1] == "v" and name[1:].isdigit() else 0
        old = packs.get(pack.family.family_id)
        if old is None or version > old[0]:
            packs[pack.family.family_id] = (version, pack)
    return [packs[k][1] for k in sorted(packs)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True, help="run directories (af_<family>_<world>_v<N>)")
    ap.add_argument("--packs", nargs="+", type=Path, required=True, help="pack folders or their manifest.json")
    ap.add_argument("--out", type=Path, required=True, help="lane output folder, e.g. outputs/authored_families/<set>")
    ap.add_argument("--stop-file", type=Path, help="written when the tripwire trips (the queue's STOP file)")
    args = ap.parse_args(argv)
    missing = [str(r) for r in args.runs if not (r / "ledger.sqlite").is_file()]
    if missing:
        ap.error("no ledger.sqlite in: " + ", ".join(missing))
    packs = load_packs(args.packs)
    rows = [row for run in sorted(args.runs) for row in feedback.outcomes(run)]
    _write(args.out / "outcomes.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    counts = {}
    for pack in packs:
        family = pack.family.family_id
        by_stage = feedback.tickets(rows, pack)
        for stage, items in by_stage.items():
            _write(args.out / "feedback" / family / f"{stage}.json", _dump(items))
        counts[family] = {stage: len(items) for stage, items in by_stage.items() if items}
    board = feedback.scoreboard(rows, packs)
    _write(args.out / "flow_scoreboard.json", _dump(board))
    _write(args.out / "flow_scoreboard.md", feedback.scoreboard_markdown(board))
    trip = feedback.tripwire(rows)
    _write(args.out / "tripwire.json", _dump(trip))
    if trip["stop"] and args.stop_file is not None:
        _write(args.stop_file, _dump(trip))
    print(json.dumps({"units": len(rows), "tickets": counts, "stop": trip["stop"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
