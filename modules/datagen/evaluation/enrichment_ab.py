from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

from modules.datagen.checks.teacher import (
    TeacherSelectionReference,
    grade_teacher_response,
    validate_teacher_prompt,
)
from modules.datagen.agents.prompts.rules import THINKING_HINTS_V8


def _jl(p: Path):
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


@dataclass
class StepOutcome:
    key: str
    stratum: str
    kind: str
    passed: bool = False
    attempts: int = 0
    first_pass_attempt: int | None = None
    reasons: collections.Counter = field(default_factory=collections.Counter)
    runner_passed: bool = False
    visibility_unknown: bool = False


def summarize(outcomes: dict[str, StepOutcome]) -> dict:
    n = len(outcomes)
    att = sum(o.attempts for o in outcomes.values())
    by_stratum = collections.defaultdict(lambda: [0, 0])
    by_kind = collections.defaultdict(lambda: [0, 0])
    reasons = collections.Counter()
    for o in outcomes.values():
        by_stratum[o.stratum][0] += o.passed
        by_stratum[o.stratum][1] += 1
        by_kind[o.kind][0] += o.passed
        by_kind[o.kind][1] += 1
        reasons.update(o.reasons)
    return {
        "steps": n,
        "passed": sum(o.passed for o in outcomes.values()),
        "attempts": att,
        "attempts_per_step": round(att / n, 2) if n else None,
        "first_attempt_pass": sum(o.first_pass_attempt == 1 for o in outcomes.values()),
        "by_kind": {k: f"{a}/{b}" for k, (a, b) in sorted(by_kind.items())},
        "by_stratum": {k: f"{a}/{b}" for k, (a, b) in sorted(by_stratum.items())},
        "reasons_per_attempt": {k: round(v / att, 3) for k, v in reasons.most_common()}
        if att
        else {},
    }


def mcnemar_exact(b: int, c: int) -> float:

    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


@dataclass(frozen=True)
class Policy:
    alpha: float = 0.05
    max_stratum_drop: int = 1
    max_ask_drop: int = 0
    max_attempts_increase: float = 0.25


def checker_diff(outcomes: dict[str, StepOutcome]) -> dict:

    gained = [o.key for o in outcomes.values() if o.passed and not o.runner_passed]
    lost = [o.key for o in outcomes.values() if o.runner_passed and not o.passed]
    lost_reasons = collections.Counter(r for k in lost for r in outcomes[k].reasons)
    return {
        "runner_passed": sum(o.runner_passed for o in outcomes.values()),
        "current_passed": sum(o.passed for o in outcomes.values()),
        "gained": gained,
        "lost": lost,
        "lost_reasons": dict(lost_reasons.most_common()),
    }


class LookLedger:


    def __init__(self, path: Path, max_looks: int = 3):
        self.path, self.max_looks = Path(path), max_looks
        self.data = (
            json.loads(self.path.read_text(encoding="utf-8"))
            if self.path.exists()
            else {"looks": []}
        )

    def count(self, dataset: str) -> int:
        return sum(x["set"] == dataset for x in self.data["looks"])

    def may_look(
        self, dataset: str, tune_verdict: str | None = None
    ) -> tuple[bool, str]:
        if dataset == "tune":
            return True, "tune set: free"
        if dataset == "independent":
            if tune_verdict != "win":
                return False, "the candidate must win on the tune set first"
            if self.count("independent") >= self.max_looks:
                return (
                    False,
                    f"independent set already looked at {self.max_looks} times in this run",
                )
            return True, "ok"
        if dataset == "holdout":
            return (
                self.count("holdout") == 0,
                "ok"
                if self.count("holdout") == 0
                else "holdout already used in this run",
            )
        return False, f"unknown set {dataset}"

    def record(self, dataset: str, candidate: str, verdict: str) -> None:
        self.data["looks"].append(
            {"set": dataset, "candidate": candidate, "verdict": verdict}
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8"
        )


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    if "--action" in argv:
        index = argv.index("--action")
        if index + 1 < len(argv):
            action = argv[index + 1]
            del argv[index : index + 2]
            argv.insert(0, action)
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--packet", type=Path, required=True)
    r.add_argument("--samples", type=Path, action="append", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--packet", type=Path, required=True, help="control packet")
    c.add_argument(
        "--candidate-packet",
        type=Path,
        help="candidate packet when its hint differs (same keys)",
    )
    c.add_argument(
        "--control",
        type=Path,
        action="append",
        required=True,
        help="control samples_all (repeat for a replicate)",
    )
    c.add_argument("--candidate", type=Path, required=True)
    c.add_argument(
        "--ledger", type=Path, help="look ledger of the run (enforces the look budget)"
    )
    c.add_argument("--set", default="tune", choices=["tune", "independent", "holdout"])
    c.add_argument(
        "--tune-verdict",
        help="the candidate's verdict on the tune set (needed for --set independent)",
    )
    c.add_argument("--name", default="candidate")
    d = sub.add_parser("checker-diff")
    d.add_argument("--packet", type=Path, required=True)
    d.add_argument("--samples", type=Path, action="append", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "report":
        print(
            json.dumps(
                summarize(regrade(a.packet, a.samples)), ensure_ascii=False, indent=1
            )
        )
    elif a.cmd == "checker-diff":
        print(
            json.dumps(
                checker_diff(regrade(a.packet, a.samples)), ensure_ascii=False, indent=1
            )
        )
    else:
        led = LookLedger(a.ledger) if a.ledger else None
        if led:
            ok, why = led.may_look(a.set, a.tune_verdict)
            if not ok:
                print(json.dumps({"refused": why}, ensure_ascii=False))
                return 2
        try:
            planned = packet_roster(a.packet)
            candidate_roster = packet_roster(a.candidate_packet or a.packet)


            def problem(row):
                return {k: v for k, v in row.items() if k != "prompt_attachment"}

            if set(planned) != set(candidate_roster) or any(
                problem(planned[k]) != problem(candidate_roster[k]) for k in planned
            ):
                raise ValueError("candidate packet changes the planned grading problem")
            if factual_packet(a.packet) != factual_packet(
                a.candidate_packet or a.packet
            ):
                raise ValueError(
                    "candidate packet changes the factual public prefix or tools"
                )
        except (ValueError, TypeError, AttributeError, KeyError, OSError) as exc:
            print(
                json.dumps(
                    {
                        "verdict": "incomplete",
                        "blocks": ["packet_roster_invalid:" + type(exc).__name__],
                    },
                    ensure_ascii=False,
                )
            )
            return 2
        controls = [regrade(a.packet, [p]) for p in a.control]
        cand = regrade(a.candidate_packet or a.packet, [a.candidate])
        res = compare(controls, cand, expected_keys=planned)
        metadata = [
            (name, key)
            for name, values in [
                ("candidate", cand),
                *[(f"control_{i}", value) for i, value in enumerate(controls)],
            ]
            for key, value in values.items()
            if key in planned
            and (
                value.kind != planned[key]["kind"]
                or value.stratum != stratum_of(planned[key])
            )
        ]
        if metadata:
            res.update(
                verdict="incomplete",
                p_mcnemar=None,
                control_passed=None,
                candidate_passed=None,
                metadata_mismatches=[
                    {"arm": name, "key": key, "field": "packet_metadata"}
                    for name, key in metadata
                ],
            )
            res["blocks"].append("packet_metadata_misaligned")
        if led:
            led.record(a.set, a.name, res["verdict"])
        print(json.dumps(res, ensure_ascii=False, indent=1))
        if res["verdict"] == "incomplete":
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
