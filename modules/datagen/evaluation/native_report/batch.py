from __future__ import annotations

from modules.datagen.runtime.storage.readonly import readonly_uri

import json
import os
import re
import sqlite3
import tempfile
from collections import Counter
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any
from typing import Mapping

import numpy as np

from modules.datagen.runtime.configuration import Config
from modules.datagen.checks.episode.batch import BatchView
from modules.datagen.checks.episode.batch import SessionStat
from modules.datagen.checks.episode.batch import build_stat
from modules.datagen.checks.episode.batch import evaluate_batch
from modules.datagen.checks.episode.batch import three_class
from modules.datagen.checks.episode.batch import train_behaviour_mix
from modules.datagen.checks.episode.batch import tvd
from modules.datagen.checks.episode.provenance import quota_class
from modules.datagen.runtime.storage.episode_store.blobs import BlobStore
from modules.datagen.runtime.paths import RunDir
from modules.datagen.sft.episodes import Admission
from modules.datagen.sft.episodes import admitted
from modules.datagen.contracts.episodes.work import ASK_TOOL

NANO = 10**9


def _sql(path: Path, query: str, *args: Any) -> list[tuple]:
    db = sqlite3.connect(readonly_uri(path), uri=True)
    try:
        return db.execute(query, args).fetchall()
    finally:
        db.close()


def _pct(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def _hist(values: list[int], top: int = 4) -> dict[str, int]:
    c = Counter(min(v, top) for v in values)
    return {(f"{k}+" if k == top else str(k)): c.get(k, 0) for k in range(top + 1)}


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _effect_kinds(run: RunDir) -> dict[str, int]:
    c: Counter[str] = Counter()
    for p in sorted(run.apps.glob("*/appspec.json")):
        for t in json.loads(p.read_text(encoding="utf-8")).get("tools", []):
            c[(t.get("effect") or {}).get("kind", "?")] += 1
    return dict(c)


def _derive_behaviour(
    turns: list[dict], terminal: str, kinds: Mapping[str, str]
) -> str:
    if terminal == "ask":
        return "ask"
    if terminal == "no_call":
        return "empty"
    writes = any(
        kinds.get(t["call"]["name"]) == "write"
        for t in turns
        if t.get("call") and t.get("result") is not None
    )
    return "act" if writes else "read_only"


class RunView:


    def _kinds_of(
        self, fields: dict, source_ref: str | None, case_id: str
    ) -> dict[str, str]:

        sha = (fields.get("case_blobs") or {}).get(case_id)
        if sha is None and source_ref and source_ref.startswith("rescue|"):
            sha = source_ref.split("|")[1]
        if sha is None:
            return self.kinds
        cat = self.blobs.get_json(sha)["public"]["catalog"]
        return {
            **self.kinds,
            **{
                t["name"]: t["kind"]
                for a in cat["apps"]
                for t in a["tools"]
                if t.get("kind")
            },
        }

    def _stat(
        self,
        case: str,
        cell: str | None,
        ro: dict,
        session: dict | None,
        kinds: Mapping[str, str],
    ) -> SessionStat:
        turns = [t for t in ro["turns"] if t["round"] >= ro.get("prefix_rounds", 0)]
        all_turns = ro["turns"]
        meta = (session or {}).get("_meta", {})
        used = [
            t["call"]["name"].split(".")[0]
            for t in all_turns
            if t.get("call")
            and t.get("result") is not None
            and t["call"]["name"] != ASK_TOOL
        ]


        asked = [
            str((t["call"].get("arguments") or {}).get("tool_name", "")).split(".")[0]
            for t in all_turns
            if t.get("call") and t["call"]["name"] == ASK_TOOL
        ]
        touched = set(used) | {a for a in asked if a}
        return build_stat(
            case_id=ro["case_id"],
            source=case,
            track=ro["track"],
            behaviour=_derive_behaviour(all_turns, ro["terminal"], kinds),
            turns=turns,
            terminal=ro["terminal"],
            kinds=kinds,
            apps=sorted(set(used)),
            app_family=meta.get("app_family")
            or meta.get("world_id")
            or (used[0] if used else None),
            multi_app=len(touched) > 1,
            utterance=(session or {}).get("audio_text"),
            prov_quotas=_prov_quotas(meta),
            cell_key=cell,
        )

    def skeletons(self) -> Counter:
        c: Counter[str] = Counter()
        for _case, a, ro in self.accepted:
            kinds = self.case_kinds[a["attempt_id"]]
            c[
                "".join(
                    KIND_LETTER.get(
                        kinds.get(
                            t["call"]["name"],
                            "meta" if t["call"]["name"] == ASK_TOOL else "",
                        ),
                        "?",
                    )
                    for t in ro["turns"]
                    if t.get("call") and t.get("result") is not None
                )
                or "-"
            ] += 1
        return c


def _cost_section(r: RunView) -> dict:
    from modules.datagen.runtime.storage.episode_store.db import EpisodeJournal

    with EpisodeJournal(r.run.ledger, None, create=False) as journal:
        accounting = journal.accounting_rows()
    kept_by_cell = Counter(f"{s.source}/{s.cell_key}" for s in r.stats)
    spend_cell: Counter[str] = Counter()
    totals = {
        key: Decimal(0) for key in ("reserved_open", "settled", "retained_uncertain")
    }
    hit = miss = missing_cache_usage = 0
    served: dict[str, Counter] = defaultdict(Counter)
    prints: dict[str, Counter] = defaultdict(Counter)
    for row in accounting:
        cost = row["charged_cost_usd"]
        totals[row["accounting_group"]] += cost
        spend_cell[f"{row['case']}/{row['cell_key']}"] += cost
        usage = row["usage"] or {}
        counts = (usage.get("cache_hit_tokens"), usage.get("cache_miss_tokens"))
        if all(value is not None for value in counts):
            hit += counts[0]
            miss += counts[1]
        else:
            missing_cache_usage += 1
        if row["served_model"] is not None:
            served[row["profile"]][row["served_model"]] += 1
        if row["fingerprint"] is not None:
            prints[row["profile"]][row["fingerprint"]] += 1
    return {
        "reserved_open_usd": float(totals["reserved_open"]),
        "settled_usd": float(totals["settled"]),
        "retained_uncertain_usd": float(totals["retained_uncertain"]),
        "usd_per_kept_session_by_cell": {
            k: float(spend_cell[k] / kept_by_cell[k])
            for k in sorted(kept_by_cell)
            if kept_by_cell[k]
        },
        "cache_hit_rate": hit / (hit + miss) if hit + miss else None,
        "cache_usage_unknown_requests": missing_cache_usage,
        "accounting_requests": len(accounting),
        "served_models": {k: dict(v) for k, v in served.items()},
        "fingerprints": {k: dict(v) for k, v in prints.items()},
    }


def _cell_mix(stats: list[SessionStat], cfg: Config) -> dict:

    from modules.datagen.sources.curriculum.cells import Cell

    cells = []
    for s in stats:
        if s.source == "c2" and s.cell_key:
            try:
                cells.append(Cell.from_key(s.cell_key))
            except ValueError:
                continue
    if not cells:
        return {"phenomena": None, "history": None}
    n = len(cells)
    ph = Counter(x for c in cells for x in c.phenomena)
    hist = Counter(c.history for c in cells)


    return {
        "phenomena": table(ph, cfg.cases.c2.phenomena),
        "history": table(hist, cfg.cases.c2.history),
    }


def _quality(r: RunView) -> dict:
    notes = [
        t["note"]
        for _c, _a, ro in r.accepted
        for t in ro["turns"]
        if t.get("note") and t["round"] >= ro.get("prefix_rounds", 0)
    ]
    words = [len(n.split()) for n in notes]
    shares = [x for s in r.stats for x in s.english_shares]
    gate_rows = _sql(
        r.run.ledger, "SELECT name, status, COUNT(*) FROM gates GROUP BY 1, 2"
    )
    critic = {st: n for name, st, n in gate_rows if name == "CRITIC_AGREE"}
    closing = Counter(s.closing for s in r.stats if s.closing)
    opening = Counter(s.opening for s in r.stats if s.opening)
    return {
        "note_words_p50": _pct(words, 50),
        "note_words_p90": _pct(words, 90),
        "english_share_p10": _pct(shares, 10),
        "top_closing_share": closing.most_common(1)[0][1] / sum(closing.values())
        if closing
        else None,
        "top_opening_share": opening.most_common(1)[0][1] / sum(opening.values())
        if opening
        else None,
        "critic_disagreement_rate": critic.get("fail", 0) / sum(critic.values())
        if critic
        else None,
        "kimi_audit_disagreement_rate": 1 - sum(r.audit_pairs) / len(r.audit_pairs)
        if r.audit_pairs
        else None,
        "gate_status_counts": {f"{name}:{st}": n for name, st, n in gate_rows},
    }
