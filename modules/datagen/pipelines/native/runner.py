from __future__ import annotations

import asyncio
import hashlib
from collections import Counter
from collections.abc import Awaitable
from collections.abc import Callable
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from datetime import datetime
from datetime import timezone
from decimal import Decimal
from typing import TYPE_CHECKING
from typing import Any

from modules.datagen.runtime.episode.adapter import TokenizerLLM
from modules.datagen.runtime.episode.backends import Halted
from modules.datagen.pipelines.native.workflow import SlotPlanned
from modules.datagen.pipelines.native.workflow import SlotWorkflow
from modules.datagen.runtime.providers.pricing import is_peak

if TYPE_CHECKING:
    from modules.datagen.sources.base import CaseSource
    from modules.datagen.runtime.configuration import Config
    from modules.datagen.runtime.configuration import RecipeIdentity
    from modules.datagen.contracts.native import GateResult
    from modules.datagen.runtime.storage.episode_store.blobs import BlobStore
    from modules.datagen.runtime.storage.episode_store.db import Ledger
    from modules.datagen.runtime.paths import RunDir
    from modules.datagen.runtime.providers.base import Provider
    from modules.datagen.runtime.providers.base import ProviderProfile
    from modules.datagen.runtime.environments.catalog import CatalogRuntime as Runtime

PEAK_POLL_S = 60.0
ALL_SLOTS = 2**31 - 1


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class RunCtx:


    cfg: Config
    recipe: RecipeIdentity
    run: RunDir
    ledger: Ledger
    blobs: BlobStore
    rt: Runtime
    providers: dict[str, Provider]
    splits: Any
    tok: object
    asr: dict[str, Any]
    deny: Any
    halt: asyncio.Event = field(default_factory=asyncio.Event)
    prompts: Mapping[str, str] = field(
        default_factory=dict
    )
    llm: object | None = None
    renderer_pin: str | None = (
        None
    )
    lineage: Callable[[Any], GateResult] | None = (
        None
    )
    gate_extra: Mapping[str, Any] = field(
        default_factory=dict
    )
    halt_reason: str | None = None
    clock: Callable[[], datetime] = _utcnow
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    halts_seen: int = field(
        init=False
    )

    def __post_init__(self) -> None:
        self.halts_seen = len(self.ledger.halts())

    @property
    def run_name(self) -> str:
        return self.run.root.name.removeprefix("datagen_")

    def renderer(self) -> object:
        return self.llm if self.llm is not None else TokenizerLLM(self.tok)

    def lineage_gate(self, case: Any) -> GateResult:
        if self.lineage is not None:
            return self.lineage(case)
        from modules.datagen.sources.curriculum.splits import lineage_gate

        return lineage_gate(case, self.splits)

    def check_halts(self) -> bool:

        if not self.halt.is_set():
            halts = self.ledger.halts()
            if len(halts) > self.halts_seen:
                self.halt_now(halts[-1]["reason"], record=False)
        return self.halt.is_set()

    def halt_now(
        self, reason: str, detail: dict | None = None, *, record: bool = True
    ) -> None:

        if self.halt.is_set():
            return
        if record:
            self.ledger.record_halt(reason, detail)
        self.halt_reason = reason
        self.halt.set()

    async def before_send(self, profile: ProviderProfile) -> None:

        while True:
            if self.check_halts():
                raise Halted(self.halt_reason or "halt")
            windows = profile.pricing.peak_windows_utc
            if not (
                self.cfg.budget.offpeak_only
                and windows
                and is_peak(self.clock(), windows)
            ):
                return
            await self.sleep(PEAK_POLL_S)


def parity_report_renderer(cfg: Config) -> str | None:

    import json

    from modules.datagen.runtime.paths import run_dir

    if not cfg.pins.parity_receipt:
        return None
    path = run_dir(cfg, "parity").root / "parity_report.json"
    if not path.is_file():
        return None
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != cfg.pins.parity_receipt:
        return None
    renderer = json.loads(data).get("renderer")
    return renderer if cfg.pins.renderer in (None, renderer) else None


def pinned_renderer(cfg: Config) -> str | None:

    from modules.datagen.runtime.paths import run_dir

    if not cfg.pins.parity_receipt:
        return None
    local = parity_report_renderer(cfg)
    if cfg.pins.renderer is None:
        return local
    present = (run_dir(cfg, "parity").root / "parity_report.json").is_file()
    return cfg.pins.renderer if local == cfg.pins.renderer or not present else None


def _committed_usd(ledger: Ledger) -> Decimal:
    s = ledger.spend()
    return s["reserved_open"] + s["settled"] + s["retained_uncertain"]


async def _watch_balance(
    ctx: RunCtx, name: str, provider: Provider, every_s: float
) -> None:
    async for balance, available in provider.poll_balance(every_s):
        if not available:
            ctx.halt_now(f"{name}:balance_unavailable", {"balance": str(balance)})
            return


async def halt_watch(ctx: RunCtx, *, poll_s: float = 1.0) -> None:

    pollers = []
    for name, prov in {id(p): (n, p) for n, p in ctx.providers.items()}.values():
        if hasattr(prov, "poll_balance"):
            every = ctx.cfg.resolve_profile(name).balance_poll_s or 20.0
            pollers.append(asyncio.create_task(_watch_balance(ctx, name, prov, every)))
    try:
        while not ctx.check_halts():
            n = ctx.ledger.counts()["dispatches"].get("uncertain_delivery", 0)
            if n > ctx.cfg.budget.max_uncertain:
                ctx.halt_now("max_uncertain", {"uncertain_delivery": n})
                break
            await asyncio.sleep(poll_s)
    finally:
        for t in pollers:
            t.cancel()
        await asyncio.gather(*pollers, return_exceptions=True)


async def run_case(
    ctx: RunCtx,
    src: CaseSource,
    *,
    pilot: int | None = None,
    max_usd: Decimal | None = None,
    parallel: int = 8,
    poll_s: float = 1.0,
) -> dict:

    slots = ctx.ledger.next_slots(src.kind, pilot if pilot is not None else ALL_SLOTS)
    budget: dict[str, str | None] = {"stop": None}

    def stop() -> str | None:
        return (
            f"halt:{ctx.halt_reason or 'halt'}" if ctx.check_halts() else budget["stop"]
        )

    sem = asyncio.Semaphore(parallel)

    async def one(slot: Any) -> dict | None:
        async with sem:
            if (
                max_usd is not None
                and stop() is None
                and _committed_usd(ctx.ledger) >= max_usd
            ):
                return None
            res = await SlotWorkflow(ctx, src, stop=stop).run(
                start_event=SlotPlanned(slot=slot)
            )
            if any(r.startswith("budget_exhausted") for r in res["reasons"]):
                budget["stop"] = "budget_exhausted"
            return res

    watch = asyncio.create_task(halt_watch(ctx, poll_s=poll_s))
    try:
        outs = await asyncio.gather(*(one(s) for s in slots))
    finally:
        watch.cancel()
        await asyncio.gather(watch, return_exceptions=True)
    done = [o for o in outs if o is not None]
    return {
        "case": src.kind,
        "slots": len(slots),
        "dispositions": dict(Counter(o["disposition"] for o in done)),
        "left_planned": len(outs) - len(done),
        "rows": sum(o["rows"] for o in done),
        "halted": ctx.halt_reason if ctx.halt.is_set() else None,
        "stopped": budget["stop"],
        "spend": ctx.ledger.spend(),
    }
