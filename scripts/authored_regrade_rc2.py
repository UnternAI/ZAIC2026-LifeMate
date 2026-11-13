from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PROMPTS = ("teacher_solver_en.md", "teacher_solver_en_speech_aod.md", "solver_format_hint_en.md")


def unpack(ref: str) -> Path:

    out = Path(tempfile.mkdtemp(prefix="regrade_rc2_"))
    archive = out / "ref.tar"
    with archive.open("wb") as f:
        subprocess.run(["git", "-C", str(REPO), "archive", ref, "modules", "common"], check=True, stdout=f)
    with tarfile.open(archive) as tar:
        tar.extractall(out, filter="data")
    archive.unlink()
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--export", required=True, type=Path)
    ap.add_argument("--checker-ref", default="origin/wip/v75pkg-switch")
    ap.add_argument("--prompts", type=Path, default=REPO / "modules" / "datagen" / "agents" / "native" / "prompts")
    args = ap.parse_args(argv[1:])
    export = args.export.resolve()
    rows = export / "rows" / "sft.jsonl"
    reports = export / "reports"
    reports.mkdir(exist_ok=True)
    verdicts, summary = reports / "regrade_rc2_verdicts.jsonl", reports / "regrade_rc2.json"
    tree = unpack(args.checker_ref)
    revision = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", args.checker_ref], capture_output=True, text=True).stdout.strip()
    command = [sys.executable, str(REPO / "scripts" / "authored_regrade_rc2_inner.py"), "--rows", str(rows), "--out", str(verdicts), "--summary", str(summary)]
    for name in PROMPTS:
        command += ["--prompt-file", str(args.prompts.resolve() / name)]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"PYTHONPATH": str(tree)}
    done = subprocess.run(command, cwd=tree, env=env, capture_output=True, text=True)
    if done.returncode != 0:
        print(done.stderr[-2000:], file=sys.stderr)
        return 2
    report = json.loads(summary.read_text(encoding="utf-8"))
    report = {"checker_ref": f"{args.checker_ref} ({revision})", **report}
    failed = [json.loads(x)["key"] for x in verdicts.read_text(encoding="utf-8").splitlines() if x.strip() and not json.loads(x)["passed"]]
    keys = reports / "regrade_rc2_failed_keys.txt"
    keys.write_text("".join(k + "\n" for k in failed), encoding="utf-8")
    mask = [sys.executable, str(REPO / "scripts" / "authored_action_only_rows.py"), "--rows", str(rows)]
    masked_failed = Path(tempfile.mkdtemp(prefix="regrade_rc2_")) / "failed_masked.jsonl"
    for extra, out in (([], export / "rows" / "sft_masked.jsonl"), (["--only-keys", str(keys)], masked_failed)):
        step = subprocess.run([*mask, "--out", str(out), *extra], capture_output=True, text=True)
        if step.returncode != 0:
            print(step.stderr[-2000:], file=sys.stderr)
            return 2
    bad = set(failed)
    kept = [x for x in rows.read_text(encoding="utf-8").splitlines() if x.strip() and (json.loads(x).get("key") or json.loads(x)["id"]) not in bad]
    masked = [x for x in masked_failed.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(kept) + len(masked) != report["rows"] or len(masked) != len(failed):
        print(f"row count does not add up: {len(kept)} full + {len(masked)} masked against {report['rows']} rows, {len(failed)} failed", file=sys.stderr)
        return 2
    (export / "rows" / "sft_rc2.jsonl").write_text("".join(x + "\n" for x in [*kept, *masked]), encoding="utf-8")
    report["files"] = {"rows/sft_rc2.jsonl": {"full": len(kept), "masked": len(masked)}, "rows/sft_masked.jsonl": {"masked": report["rows"]}}
    summary.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("checker_ref", "rows", "passed", "failed", "by_kind", "reasons", "files")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
