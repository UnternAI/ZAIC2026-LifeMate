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
