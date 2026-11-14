from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time
from collections import deque
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from workflows import Workflow, step
from workflows.events import StartEvent, StopEvent
from workflows.context import Context

from modules.datagen.contracts.native import canonical_hash
from modules.datagen.sources.synthetic.c3_selection import load_train_catalog
from modules.datagen.world.denylist import DenyList
from modules.datagen.world.semantic_alias import (
    AliasBundleGen,
    AliasAuditGen,
    AliasWork,
    AliasRecord,
    bundle_issues,
    profile_map,
)


class DeliveryUnknown(RuntimeError):
    pass


class AdaptiveWidth:
    def __init__(self, cap, clock=time.monotonic, *, threshold=3, recovery_seconds=60):
        self.maximum = self.cap = cap
        self.threshold, self.recovery_seconds = threshold, recovery_seconds
        self.active = 0
        self.clock = clock
        self.last = clock()
        self.hits = deque()
        self.cv = threading.Condition()

    def signal_429(self):
        with self.cv:
            now = self.clock()
            self.hits.append(now)
            while self.hits and self.hits[0] < now - 60:
                self.hits.popleft()
            if len(self.hits) >= self.threshold:
                self.cap = max(1, self.cap // 2)
                self.hits.clear()
            self.last = now

    def enter(self):
        with self.cv:
            while True:
                if self.clock() - self.last >= self.recovery_seconds:
                    self.cap = min(self.maximum, self.cap + max(1, (self.cap + 3) // 4))
                    self.last = self.clock()
                if self.active < self.cap:
                    self.active += 1
                    return
                self.cv.wait(20)

    def leave(self):
        with self.cv:
            self.active -= 1
            self.cv.notify_all()


class Calls:
    def __init__(self, out, provider, ceiling=600, limiter=None):
        self.out, self.provider, self.ceiling = out, provider, ceiling
        self.limiter = limiter
        self.lock = threading.Lock()
        self.db = sqlite3.connect(out / "ledger.sqlite", check_same_thread=False)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY,status TEXT,request_sha TEXT,response_file TEXT,usage TEXT)"
        )
        self.db.commit()


class State(TypedDict, total=False):
    app: dict
    round: int
    generation: dict | None
    status: str
    reasons: list[str]
    evidence: list[dict]
    gates: dict


class Batch(Workflow):
    def __init__(self, apps, graph, out, width, seeds=None):
        super().__init__(timeout=None)
        self.apps, self.graph, self.out, self.width = apps, graph, out, width
        self.seeds = seeds or {}

    @step
    async def run_apps(self, ctx: Context, ev: StartEvent) -> StopEvent:
        sem = asyncio.Semaphore(self.width)


        results = await asyncio.gather(*(one(a) for a in self.apps))
        return StopEvent(result=dict(results))


if __name__ == "__main__":
    main()
