from __future__ import annotations

import fcntl
import json
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import ROUND_UP, Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Literal, Sequence

from lmgen.contracts import ArtifactRef, Disposition, GateResult, RejectKind
from lmgen.schemas.persist import AttemptRow, PlanRowRecord

if TYPE_CHECKING:
    from lmgen.config import RecipeIdentity
    from lmgen.providers.base import ChatResponse

SlotStatus = Literal["planned", "authoring", "authored", "solving", "verifying", "done"]
DispatchStatus = Literal["reserved", "sent", "delivered", "failed_retryable", "failed_fatal", "failed_bug",
                         "uncertain_delivery", "refunded"]
_SETTLE_STATUSES = frozenset({"delivered", "failed_retryable", "failed_fatal", "failed_bug",
                              "uncertain_delivery", "refunded"})
_NANO = 10**9


class LedgerError(RuntimeError):
    ...


class BudgetExhausted(Exception):
    ...


@dataclass(frozen=True)
class HourCap:


    hours: float
    timeout_s: float


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _nano(usd: Decimal) -> int:
    return int((Decimal(usd) * _NANO).to_integral_value(rounding=ROUND_UP))


def _usd(nano: int | None) -> Decimal:
    return Decimal(nano or 0) / _NANO


class Ledger:


    def __init__(self, path: Path, recipe: RecipeIdentity | None, *, create: bool,
                 usd_cap: Decimal | None = None, per_case_usd: dict[str, Decimal] | None = None,
                 hour_caps: dict[str, HourCap] | None = None, c2_domains_hash: str | None = None):
        self.path = Path(path)
        self.read_only = recipe is None
        self.usd_cap = None if usd_cap is None else Decimal(usd_cap)
        self.per_case_usd = {k: Decimal(v) for k, v in (per_case_usd or {}).items()}
        self.hour_caps = dict(hour_caps or {})
        self._lock = threading.RLock()
        self._depth = 0
        self._lock_fd = None
        if self.read_only:
            if not self.path.exists():
                raise FileNotFoundError(self.path)
            self._db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False,
                                       isolation_level=None)
            return
        if not create and not self.path.exists():
            raise FileNotFoundError(f"{self.path} (use create=True to start a run)")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_fd = open(self.path.with_name("run.lock"), "w")
        try:
            fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            self._lock_fd.close()
            raise LedgerError(f"{self.path}: another process holds run.lock") from e
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.executescript(_SCHEMA)
        self._bind_recipe(recipe)
        self._bind_c2_domains(c2_domains_hash)

    def _has_c2_slots(self) -> bool:
        return self._one("SELECT 1 FROM slots WHERE case_='c2' LIMIT 1") is not None

    def _stored_c2_domains_hash(self) -> str | None:
        row = self._one("SELECT value FROM meta WHERE key='c2_domains_hash'")
        return None if row is None else row[0]

    def _bind_c2_domains(self, current: str | None) -> None:

        if self.read_only:
            return
        stored = self._stored_c2_domains_hash()
        if not self._has_c2_slots():
            return
        if current is None:
            self.close()
            raise LedgerError("configs/domains.yaml: cannot open a C2 ledger without domains_yaml_hash")
        if stored is None:
            self.close()
            raise LedgerError(
                "configs/domains.yaml: C2 ledger has no bound domains hash; start a new run")
        if stored != current:
            self.close()
            raise LedgerError(
                f"configs/domains.yaml changed: ledger has {stored[:12]}, this run has {current[:12]}; "
                "resume refuses when domain card values change (start a new run)")

    def _stamp_c2_domains(self, current: str) -> None:
        stored = self._stored_c2_domains_hash()
        if stored is None:
            self._db.execute("INSERT INTO meta VALUES ('c2_domains_hash', ?)", (current,))
        elif stored != current:
            raise LedgerError(
                f"configs/domains.yaml changed: ledger has {stored[:12]}, this run has {current[:12]}; "
                "cannot plan more C2 slots under a different domains.yaml")

    def _bind_recipe(self, recipe: RecipeIdentity) -> None:
        digest = recipe.digest()
        row = self._db.execute("SELECT value FROM meta WHERE key='recipe_digest'").fetchone()
        if row is None:
            with self.transaction():
                self._db.executemany("INSERT INTO meta VALUES (?, ?)", [
                    ("recipe_digest", digest), ("recipe_json", recipe.model_dump_json()), ("created", _now())])
        elif row[0] != digest:
            self.close()
            raise LedgerError(f"recipe mismatch: ledger has {row[0][:12]}, this run is {digest[:12]}; "
                              "start a new run (resume refuses a changed recipe)")

    def close(self) -> None:
        self._db.close()
        if self._lock_fd is not None:
            self._lock_fd.close()
            self._lock_fd = None

    def __enter__(self) -> Ledger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def recipe_digest(self) -> str:
        return self._db.execute("SELECT value FROM meta WHERE key='recipe_digest'").fetchone()[0]

    @contextmanager
    def transaction(self) -> Iterator[None]:

        if self.read_only:
            raise LedgerError("ledger is open read-only")
        with self._lock:
            if self._depth:
                self._depth += 1
                try:
                    yield
                finally:
                    self._depth -= 1
                return
            self._db.execute("BEGIN IMMEDIATE")
            self._depth = 1
            try:
                yield
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            else:
                self._db.execute("COMMIT")
            finally:
                self._depth = 0

    def _one(self, sql: str, *args: Any) -> tuple | None:
        with self._lock:
            return self._db.execute(sql, args).fetchone()

    def _all(self, sql: str, *args: Any) -> list[tuple]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()


    def set_slot(self, plan_id: str, status: SlotStatus, **fields: Any) -> None:

        if status == "done":
            raise LedgerError("use dispose() to finish a slot")
        with self.transaction():
            row = self._one("SELECT disposition, fields FROM slots WHERE plan_id=?", plan_id)
            if row is None:
                raise LedgerError(f"unknown slot {plan_id}")
            if row[0] is not None:
                raise LedgerError(f"slot {plan_id} is already {row[0]}")
            merged = {**json.loads(row[1]), **fields}
            self._db.execute("UPDATE slots SET status=?, fields=?, updated=? WHERE plan_id=?",
                             (status, json.dumps(merged, sort_keys=True), _now(), plan_id))

    def slot_fields(self, plan_id: str) -> dict:
        row = self._one("SELECT fields FROM slots WHERE plan_id=?", plan_id)
        if row is None:
            raise LedgerError(f"unknown slot {plan_id}")
        return json.loads(row[0])

    def dispose(self, plan_id: str, disposition: Disposition, reject_kind: RejectKind | None,
                reasons: Sequence[str]) -> None:

        if (disposition == "rejected") != (reject_kind is not None):
            raise LedgerError("reject_kind is required for, and only for, rejected slots")
        with self.transaction():
            row = self._one("SELECT disposition FROM slots WHERE plan_id=?", plan_id)
            if row is None:
                raise LedgerError(f"unknown slot {plan_id}")
            if row[0] is not None:
                raise LedgerError(f"slot {plan_id} already disposed as {row[0]}")
            self._db.execute(
                "UPDATE slots SET status='done', disposition=?, reject_kind=?, reasons=?, updated=? WHERE plan_id=?",
                (disposition, reject_kind, json.dumps(list(reasons), ensure_ascii=False), _now(), plan_id))


    def busy_hours(self, profile: str, *, timeout_s: float, now: datetime | None = None) -> float:

        now = now or datetime.now(timezone.utc)
        spans = []
        for created, updated, status in self._all(
                "SELECT created, updated, status FROM dispatches WHERE profile=? AND status != 'refunded'", profile):
            start = datetime.fromisoformat(created)
            if status in ("reserved", "sent"):
                end = now
            elif status == "uncertain_delivery":
                end = start + timedelta(seconds=timeout_s)
            else:
                end = datetime.fromisoformat(updated)
            spans.append((start, max(start, end)))
        total, cur = timedelta(0), None
        for start, end in sorted(spans):
            if cur is None or start > cur[1]:
                if cur is not None:
                    total += cur[1] - cur[0]
                cur = [start, end]
            else:
                cur[1] = max(cur[1], end)
        if cur is not None:
            total += cur[1] - cur[0]
        return total.total_seconds() / 3600

    def _dispatch_status(self, dispatch_id: str) -> str:
        row = self._one("SELECT status FROM dispatches WHERE dispatch_id=?", dispatch_id)
        if row is None:
            raise LedgerError(f"unknown dispatch {dispatch_id}")
        return row[0]

    def mark_sent(self, dispatch_id: str) -> None:

        with self.transaction():
            st = self._dispatch_status(dispatch_id)
            if st != "reserved":
                raise LedgerError(f"{dispatch_id} is {st}, expected reserved")
            self._db.execute("UPDATE dispatches SET status='sent', updated=? WHERE dispatch_id=?", (_now(), dispatch_id))

    def settle(self, dispatch_id: str, status: DispatchStatus, *, resp: ChatResponse | None = None,
               usd: Decimal | None = None, error: dict | None = None) -> None:

        if status not in _SETTLE_STATUSES:
            raise LedgerError(f"{status} is not a settle status")
        with self.transaction():
            st = self._dispatch_status(dispatch_id)
            if st not in ("reserved", "sent"):
                raise LedgerError(f"{dispatch_id} is already {st}")
            meta = None
            if resp is not None:
                meta = json.dumps({
                    "request_sha256": resp.request_sha256, "response_id": resp.response_id,
                    "served_model": resp.served_model, "fingerprint": resp.fingerprint,
                    "finish_reason": resp.finish_reason, "latency_s": resp.latency_s, "from_cache": resp.from_cache,
                    "usage": {k: getattr(resp.usage, k) for k in (
                        "input_tokens", "output_tokens", "cache_hit_tokens", "cache_miss_tokens", "reasoning_tokens")}})
            settled = None if usd is None else _nano(usd)
            if status == "delivered" and settled is None:
                settled = self._one("SELECT reserved_n FROM dispatches WHERE dispatch_id=?", dispatch_id)[0]
            self._db.execute(
                "UPDATE dispatches SET status=?, settled_n=?, resp=?, error=?, updated=? WHERE dispatch_id=?",
                (status, settled, meta,
                 None if error is None else json.dumps(error, ensure_ascii=False), _now(), dispatch_id))


    def record_attempt(self, rollout_ref: ArtifactRef, attempt: AttemptRow) -> None:

        with self.transaction():
            try:
                self._db.execute(
                    "INSERT INTO attempts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (attempt.attempt_id, attempt.plan_id, attempt.case, attempt.track, attempt.rung, attempt.k,
                     attempt.role, attempt.profile, attempt.terminal, attempt.final_hash, rollout_ref.sha256, _now()))
            except sqlite3.IntegrityError as e:
                raise LedgerError(f"attempt {attempt.attempt_id} already recorded") from e


    def record_gates(self, attempt_id: str, results: Sequence[GateResult]) -> None:
        with self.transaction():
            self._db.executemany(
                "INSERT INTO gates (attempt_id, name, status, result) VALUES (?,?,?,?)",
                [(attempt_id, r.name, r.status, r.model_dump_json()) for r in results])

    def gates_for(self, attempt_id: str) -> list[GateResult]:
        return [GateResult.model_validate_json(r[0])
                for r in self._all("SELECT result FROM gates WHERE attempt_id=? ORDER BY id", attempt_id)]

    def record_halt(self, reason: str, detail: dict | None = None) -> None:
        with self.transaction():
            self._db.execute("INSERT INTO halts (reason, detail, created) VALUES (?,?,?)",
                             (reason, None if detail is None else json.dumps(detail, ensure_ascii=False), _now()))

    def halts(self) -> list[dict]:
        return [{"reason": r[0], "detail": json.loads(r[1]) if r[1] else None, "created": r[2]}
                for r in self._all("SELECT reason, detail, created FROM halts ORDER BY id")]


    def spend(self) -> dict:


        total = parts(None)
        return {**total, "by_case": parts("case_"), "by_profile": parts("profile")}

    def counts(self) -> dict:

        cases: dict[str, dict] = {}
        for case, status, disp, kind, n in self._all(
                "SELECT case_, status, disposition, reject_kind, COUNT(*) FROM slots GROUP BY 1,2,3,4"):
            c = cases.setdefault(case, {"planned": 0, "accepted": 0, "rejected_fail": 0, "rejected_unknown": 0,
                                        "blocked_infra": 0, "unsent": 0, "open": 0, "by_stage": {}})
            c["planned"] += n
            key = "open" if disp is None else f"rejected_{kind}" if disp == "rejected" else disp
            c[key] += n
            c["by_stage"][status] = c["by_stage"].get(status, 0) + n
        total = {k: sum(c[k] for c in cases.values()) for k in
                 ("planned", "accepted", "rejected_fail", "rejected_unknown", "blocked_infra", "unsent", "open")}
        dispatches = {s: n for s, n in self._all("SELECT status, COUNT(*) FROM dispatches GROUP BY 1")}
        return {"cases": cases, "total": total, "dispatches": dispatches}
