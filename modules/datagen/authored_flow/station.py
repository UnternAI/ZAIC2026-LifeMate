from __future__ import annotations
import asyncio, fcntl, hashlib, importlib.util, json, os, subprocess, sys, time, types
from contextlib import contextmanager
from pathlib import Path
from .prompts import *
from .ledger import InfraError
from modules.datagen.contracts.authored_flow import CheckResult, GateResult, SlotJob, SealLine, digest

PY = sys.executable
DEFAULT_TREE = Path(__file__).resolve().parents[3]


def load_engine(tree, pin=None):
    tree = Path(tree).resolve()
    head = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if pin and not head.startswith(pin):
        raise InfraError("engine pin differs from checkout HEAD")
    path = tree / "scripts/authored_topup_stations/pipeline.py"
    spec = importlib.util.spec_from_file_location("_authored_pinned_pipeline", path)
    module = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(module)
    module.SLOT_IN = SLOT_IN
    return module, head


class Family:
    def __init__(self, root, family, args, ledger):
        self.root, self.family, self.args, self.ledger = Path(root).resolve(), family, args, ledger
        self.tree = Path(args.tree).resolve()
        self.pipeline, self.pin = load_engine(self.tree, args.pin)
        self.out = Path(args.out) / family
        self.out.mkdir(parents=True, exist_ok=True)
        self.lock = asyncio.Lock()
        self.system = ""
        self.plan = {}
        self.frozen = {}

    def _ctx(self):
        owner = self
        class Context(self.pipeline.Ctx):
            def pin(self):
                return owner.pin
            def announce(self):

                self.log("announce_skipped", reason="L3 owns seal")
        self.c = Context(types.SimpleNamespace(root=str(self.root), code=str(self.tree), family=self.family, out=str(self.out)))


    def _guard_paths(self):
        for name in ("pack", "base"):
            if not Path(self.plan[name]).resolve().is_relative_to(self.root):
                raise InfraError("plan paths leave the assigned root; copied plans are unsafe")

    def guard(self):
        if self.frozen and self.frozen_hashes() != self.frozen:
            raise InfraError("frozen pack files changed")


    def jobs(self):
        return [SlotJob(root=str(self.root), family=self.family, version=self.c.version, slot=k, table=self.args.topup,
                        cell=v, plan_sha=digest(self.plan), pin=self.pin) for k,v in self.plan["slots"].items()]

    def repair_message(self, slot, result):
        return REPAIR.format(slot=slot, report_note="", issues="\n".join(f"- [{i.get('stage')}] {i.get('where')} {i.get('code')}: {i.get('message')}" for i in result.issues),
                             report=clip(self.report_view(result.report), 9000) if result.report else "(none)", siblings=self.siblings_text(slot))

    def review_message(self, state):
        flagged = [r for r in state.reviews if r.round == state.repairs_used["review"] and r.verdict.verdict != "pass"]
        return REVIEW_REPAIR.format(slot=state.job.slot, blockers="\n".join(f"- {b.kind} ({b.class_}): {b.detail}" for r in flagged for b in r.verdict.blockers) or "- unparsed verdict",
                                    blind=clip([r.blind.model_dump() for r in flagged], 3000), report=clip(self.report_view(state.check.report), 7000))

    def finish(self):
        self.guard()
        with machine_check_lock():
            rc = self.pipeline.finish(self.c, {"blockers": []})
        self.guard()
        return rc

    def frozen_hashes(self) -> dict[str, str]:
        out = {}
        for f in sorted(self.c.pack.rglob("*.json")):
            rel = f.relative_to(self.c.pack).as_posix()
            if rel in ("family.json", "manifest.json") or (rel.split("/")[0] in ("flows", "scenarios") and f.stem in self.plan["slots"]):
                continue
            out[rel] = sha(f.read_bytes())
        return out


    def example_slots(self) -> list[str]:

        base = Path(self.plan["base"])
        rows = []
        for f in sorted((base / "flows").glob("*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            cell = d.get("cell") or {}
            if cell.get("behaviour") != "act":
                continue
            rows.append((f.stem, cell.get("history"), bool(cell.get("multi_app")), len((d.get("blueprint") or {}).get("calls", []))))
        pick: list[str] = []
        for want in (lambda r: r[1] != "none" and r[3] >= 2, lambda r: r[1] == "none" and r[2], lambda r: r[0].startswith("w1")):
            for r in rows:
                if r[0] not in pick and want(r):
                    pick.append(r[0])
                    break
        for r in rows:
            if len(pick) >= 3:
                break
            if r[0] not in pick:
                pick.append(r[0])
        return pick[:3]


    def task(self, slot: str) -> str:
        keys = list(self.plan["slots"])
        i = keys.index(slot)
        entry = {k: v for k, v in self.plan["slots"][slot].items()}
        sib = [f"{k} ({self.plan['slots'][k].get('candidates', {}).get('flow') or '/'.join(self.plan['slots'][k].get('flows', {}))}, "
               f"{', '.join(self.plan['slots'][k].get('t_tools') or [])})" for k in self.c.slots() if k != slot]
        return TASK.format(slot=slot, topup=self.args.topup, entry=clip(entry, 12000), suggest=clip((self.plan.get("suggest") or {}).get("slots", {}).get(slot), 2000),
                           siblings="; ".join(sib) or "none", voice=slot_voice(self.family, i, self.args.topup), guide=GUIDE.get(self.args.topup, ""))


    @staticmethod
    def report_view(srep: dict | None) -> dict:
        if not srep:
            return {}
        s = (srep.get("sessions") or [{}])[0]
        return {"calls": [{"name": c.get("name"), "arguments": c.get("arguments"), "result": c.get("result")} for c in s.get("calls", [])],
                "history": s.get("history"), "must_say": s.get("must_say"), "must_not_say": [x for x in s.get("must_not_say", []) if "." not in str(x) or " " in str(x)],
                "gold_only": s.get("gold_only"), "topup": srep.get("topup"), "request": [c.get("request") for c in s.get("cases", [])[:1]]}


class FamilyCheckCoordinator:

    def __init__(self, family):
        self.family = family
        self.pending = []
        self.worker = None
        self.processes = 0

    async def submit(self, slot):
        future = asyncio.get_running_loop().create_future()
        self.pending.append((slot, future))
        if self.worker is None:
            self.worker = asyncio.create_task(self._drain())
        return await future

    async def _drain(self):
        try:
            while self.pending:
                await asyncio.sleep(.05)
                async with self.family.lock:
                    batch, self.pending = self.pending, []
                    try:
                        rc, report, at = await asyncio.to_thread(self.family.check)
                        self.processes += 1
                        src, dst = self.family.root / "check" / self.family.family, self.family.root / "check_orch" / self.family.family
                        (dst / "slots").mkdir(parents=True, exist_ok=True)
                        for path in [src / "report.json", *sorted((src / "slots").glob("*.json"))]:
                            (dst / path.relative_to(src)).write_bytes(path.read_bytes())
                        for slot, future in batch:
                            issues, srep = self.family.slot_state(slot, report, at)


                            global_issues = [i for i in report.get("issues", []) if not SLOT_IN.search(str(i.get("where", "")))]
                            issues = issues + global_issues
                            result = CheckResult(rc=rc, stage=report.get("stage"), issues=issues, report=srep or {}, slot_report_sha=digest(srep) if srep else None)
                            if not future.done():
                                future.set_result(result)
                    except Exception as exc:
                        for _, future in batch:
                            if not future.done():
                                future.set_exception(InfraError(f"family check failed: {type(exc).__name__}"))
        finally:
            self.worker = None
