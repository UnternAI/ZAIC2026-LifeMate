from __future__ import annotations
import glob
import json
import os
import re
from pathlib import Path
from modules.datagen.contracts.authored_batch import AuditVoteGen, AdjudicationGen
ID = re.compile(r"^lmgen-c2-[0-9a-f]{20}-[a-z]\d$")
CATS_OTHER = ["other_app_fits"]


def as_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {"_unparsed": text[:500]}
    except ValueError:
        return {"_unparsed": text[:500]}


def read_ids(path: str) -> list:
    text = Path(path).read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        return [str(x) for x in json.loads(text)]
    ids = []
    for l in text.splitlines():
        l = l.strip()
        if not l:
            continue
        if l.startswith("{"):
            ids.append(json.loads(l)["id"])
        else:
            ids.append(re.split(r"[\s|]+", l)[0])
    return ids


import asyncio
import hashlib
import itertools
import sqlite3
import time
from collections import Counter
from typing import Awaitable, Callable

from pydantic import ValidationError

Ask = Callable[[str, str], Awaitable[tuple[str, dict]]]


class DeliveryUnknown(RuntimeError):
    ...


class ConfirmedNotSent(RuntimeError):
    ...


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                      default=str).encode()).hexdigest()


class Ledger:


    def get(self, key: str) -> dict | None:
        r = self.db.execute('SELECT * FROM operations WHERE op_key=?', (key,)).fetchone()
        return dict(r) if r else None


    def counts(self) -> dict[str, int]:
        return dict(self.db.execute('SELECT status,count(*) FROM operations GROUP BY status'))

    def close(self):
        self.db.close()


class DefaultAsk:

    identity = 'qwen-audit-post-v1'


    async def aclose(self):
        if self.owns_client:
            await self.client.aclose()


def default_ask(width: int = 64) -> DefaultAsk:
    return DefaultAsk(width)
