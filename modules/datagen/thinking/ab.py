from __future__ import annotations

import argparse
import collections
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from ..job_teacher_checker import TeacherSelectionReference, grade_teacher_response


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
    return {"steps": n, "passed": sum(o.passed for o in outcomes.values()), "attempts": att,
            "attempts_per_step": round(att / n, 2) if n else None,
            "first_attempt_pass": sum(o.first_pass_attempt == 1 for o in outcomes.values()),
            "by_kind": {k: f"{a}/{b}" for k, (a, b) in sorted(by_kind.items())},
            "by_stratum": {k: f"{a}/{b}" for k, (a, b) in sorted(by_stratum.items())},
            "reasons_per_attempt": {k: round(v / att, 3) for k, v in reasons.most_common()} if att else {}}


def mcnemar_exact(b: int, c: int) -> float:

    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


@dataclass(frozen=True)
class Policy:
    alpha: float = 0.05
    max_stratum_drop: int = 1
    max_ask_drop: int = 0
    max_attempts_increase: float = 0.25


def compare(controls: list[dict[str, StepOutcome]], candidate: dict[str, StepOutcome], policy: Policy = Policy()) -> dict:

    ctrl = controls[0]
    keys = sorted(set(ctrl) & set(candidate))
    only_ctrl = [k for k in keys if ctrl[k].passed and not candidate[k].passed]
    only_cand = [k for k in keys if candidate[k].passed and not ctrl[k].passed]
    p = mcnemar_exact(len(only_ctrl), len(only_cand))
    net = len(only_cand) - len(only_ctrl)
    noise = None
    if len(controls) > 1:
        rep = controls[1]
        common = sorted(set(ctrl) & set(rep))
        noise = sum(ctrl[k].passed != rep[k].passed for k in common)
    drops = {}
    for s in sorted({ctrl[k].stratum for k in keys}):
        ks = [k for k in keys if ctrl[k].stratum == s]
        d = sum(ctrl[k].passed for k in ks) - sum(candidate[k].passed for k in ks)
        if d > 0:
            drops[s] = d
    ask_drop = sum(ctrl[k].passed for k in keys if ctrl[k].kind == "ask") - \
        sum(candidate[k].passed for k in keys if candidate[k].kind == "ask")
    att = lambda o: sum(o[k].attempts for k in keys) / max(1, len(keys))
    att_c, att_n = att(ctrl), att(candidate)
    blocks = [f"stratum {s} -{d}" for s, d in drops.items() if d > policy.max_stratum_drop]
    if ask_drop > policy.max_ask_drop:
        blocks.append(f"ask -{ask_drop}")
    if att_n > att_c * (1 + policy.max_attempts_increase):
        blocks.append(f"attempts {att_c:.2f} -> {att_n:.2f}")
    significant = p < policy.alpha and (noise is None or abs(net) > noise)
    if significant and net > 0 and not blocks:
        verdict = "win"
    elif significant and net < 0:
        verdict = "lose"
    else:
        verdict = "tie"
    return {"verdict": verdict, "paired_steps": len(keys), "control_passed": sum(ctrl[k].passed for k in keys),
            "candidate_passed": sum(candidate[k].passed for k in keys), "only_control": len(only_ctrl),
            "only_candidate": len(only_cand), "p_mcnemar": round(p, 4), "control_noise_flips": noise,
            "stratum_drops": drops, "ask_drop": ask_drop, "attempts_per_step": [round(att_c, 2), round(att_n, 2)],
            "blocks": blocks}


def checker_diff(outcomes: dict[str, StepOutcome]) -> dict:

    gained = [o.key for o in outcomes.values() if o.passed and not o.runner_passed]
    lost = [o.key for o in outcomes.values() if o.runner_passed and not o.passed]
    lost_reasons = collections.Counter(r for k in lost for r in outcomes[k].reasons)
    return {"runner_passed": sum(o.runner_passed for o in outcomes.values()),
            "current_passed": sum(o.passed for o in outcomes.values()),
            "gained": gained, "lost": lost, "lost_reasons": dict(lost_reasons.most_common())}


class LookLedger:


    def __init__(self, path: Path, max_looks: int = 3):
        self.path, self.max_looks = Path(path), max_looks
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {"looks": []}

    def count(self, dataset: str) -> int:
        return sum(x["set"] == dataset for x in self.data["looks"])

    def may_look(self, dataset: str, tune_verdict: str | None = None) -> tuple[bool, str]:
        if dataset == "tune":
            return True, "tune set: free"
        if dataset == "independent":
            if tune_verdict != "win":
                return False, "the candidate must win on the tune set first"
            if self.count("independent") >= self.max_looks:
                return False, f"independent set already looked at {self.max_looks} times in this run"
            return True, "ok"
        if dataset == "holdout":
            return (self.count("holdout") == 0, "ok" if self.count("holdout") == 0 else "holdout already used in this run")
        return False, f"unknown set {dataset}"

    def record(self, dataset: str, candidate: str, verdict: str) -> None:
        self.data["looks"].append({"set": dataset, "candidate": candidate, "verdict": verdict})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--packet", type=Path, required=True)
    r.add_argument("--samples", type=Path, action="append", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--packet", type=Path, required=True, help="control packet")
    c.add_argument("--candidate-packet", type=Path, help="candidate packet when its hint differs (same keys)")
    c.add_argument("--control", type=Path, action="append", required=True, help="control samples_all (repeat for a replicate)")
    c.add_argument("--candidate", type=Path, required=True)
    c.add_argument("--ledger", type=Path, help="look ledger of the run (enforces the look budget)")
    c.add_argument("--set", default="tune", choices=["tune", "independent", "holdout"])
    c.add_argument("--tune-verdict", help="the candidate's verdict on the tune set (needed for --set independent)")
    c.add_argument("--name", default="candidate")
    d = sub.add_parser("checker-diff")
    d.add_argument("--packet", type=Path, required=True)
    d.add_argument("--samples", type=Path, action="append", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "report":
        print(json.dumps(summarize(regrade(a.packet, a.samples)), ensure_ascii=False, indent=1))
    elif a.cmd == "checker-diff":
        print(json.dumps(checker_diff(regrade(a.packet, a.samples)), ensure_ascii=False, indent=1))
    else:
        led = LookLedger(a.ledger) if a.ledger else None
        if led:
            ok, why = led.may_look(a.set, a.tune_verdict)
            if not ok:
                print(json.dumps({"refused": why}, ensure_ascii=False))
                return 2
        controls = [regrade(a.packet, [p]) for p in a.control]
        cand = regrade(a.candidate_packet or a.packet, [a.candidate])
        res = compare(controls, cand)
        if led:
            led.record(a.set, a.name, res["verdict"])
        print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
