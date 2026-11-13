from __future__ import annotations

import json
import sys
from pathlib import Path

from modules.datagen.sources.asr.authored import clean_sha


def fill(pack: Path) -> list[str]:

    problems = []
    for asr_path in sorted((pack / "asr").glob("*.json")):
        scenario_path = pack / "scenarios" / asr_path.name
        if not scenario_path.is_file():
            problems.append(f"{asr_path.name}: no scenario file")
            continue
        asr = json.loads(asr_path.read_text(encoding="utf-8"))
        requests = json.loads(scenario_path.read_text(encoding="utf-8")).get("requests", {})
        errors = []
        for role, lines in (asr.get("hyps") or {}).items():
            request = requests.get(role)
            if request is None:
                errors.append(f"role {role!r} has no request in the scenario")
                continue
            texts = [v["audio_text"] for v in request.get("variants", ())]
            user_turns = list(request.get("history_texts", ()))[0::2]
            for name, hyps, clean in (
                ("variants", lines.get("variants", []), texts),
                ("history", lines.get("history", []), user_turns),
            ):
                if len(hyps) != len(clean):
                    errors.append(f"role {role!r} {name}: {len(hyps)} line pairs for {len(clean)} texts")
                    continue
                for pair, text in zip(hyps, clean):
                    pair["clean_sha"] = clean_sha(text)
        if errors:
            problems.append(f"{asr_path.name}: " + "; ".join(errors))
            continue
        asr_path.write_text(json.dumps(asr, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    pack = Path(argv[1])
    if not (pack / "asr").is_dir():
        print(f"{pack}/asr not found", file=sys.stderr)
        return 2
    problems = fill(pack)
    for line in problems:
        print(line, file=sys.stderr)
    print(json.dumps({"pack": str(pack), "files": len(list((pack / "asr").glob("*.json"))), "problems": len(problems)}))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
